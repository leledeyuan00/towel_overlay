"""Optional end-to-end check with local Chrome, Playwright and a disposable root."""

import argparse
import secrets
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from towel_features import data, web


def run(out, chrome):
    out.mkdir(exist_ok=True, parents=True)
    code = secrets.token_hex(8)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        workspace = web.Workspace(tmp, Path("runs/v10/resnet/best.pt"))
        for f in sorted(Path("pics/towel_tem").glob("*.jpg"))[:2]:
            data.import_image(tmp, f)
        server = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(workspace, code))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(executable_path=chrome)
        for width, height in ((1366, 820), (390, 844)):
            page = browser.new_page(viewport=dict(width=width, height=height), has_touch=width < 600)
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("dialog", lambda d: d.accept())
            page.set_default_timeout(15000)
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.fill("#code", code)
            page.click("#login button")
            expect(page.locator("#count")).to_have_text("1 / 2")
            assert page.evaluate("document.body.scrollWidth <= innerWidth")
            box = page.locator("canvas").bounding_box()

            def point(x, y):
                return box["x"]+x*box["width"], box["y"]+y*box["height"]

            def mark(x, y):
                (page.mouse.click if width > 600 else page.touchscreen.tap)(*point(x, y))

            def pixels():
                return page.evaluate("""() => {
                  const c=document.querySelector("canvas");
                  const d=c.getContext("2d").getImageData(0,0,c.width,c.height).data;
                  let sum=0; for(let i=0;i<d.length;i+=16)sum+=d[i]+d[i+1];
                  return sum;
                }""")

            baseline = pixels()
            assert baseline > 10000
            if width > 600:
                page.click("#predict")
                expect(page.locator("#message")).to_contain_text("模型草稿", timeout=15000)
                assert pixels() != baseline
                page.click("#save")
                expect(page.locator("#message")).to_contain_text("已保存")
                page.focus("#workspace")
                cursors = set()
                for key, tool in (("c", "corner"), ("r", "erase_polygon"), ("a", "edge"), ("e", "eraser")):
                    page.keyboard.press(key)
                    expect(page.locator("#tools .active")).to_have_id("tool-" + tool)
                    expect(page.locator("#canvas")).to_be_focused()
                    cursors.add(page.locator("#canvas").evaluate("""async c => {
                        const image = new Image();
                        image.src = getComputedStyle(c).cursor.split('"')[1];
                        await image.decode();
                        return image.src;
                    }"""))
                assert len(cursors) == 4
                for field in ("#radius", "#layer"):
                    page.press(field, "r")
                    expect(page.locator("#tools .active")).to_have_id("tool-eraser")
                page.mouse.move(*point(.3, .3))
                page.mouse.down()
                page.mouse.move(*point(.5, .7), steps=15)
                page.mouse.up()
                page.keyboard.press("a")
            else:
                page.click("#tool-edge")
            mark(.28, .58)
            mark(.43, .46)
            mark(.67, .56)
            if width > 600:
                page.keyboard.press("a")
                page.keyboard.down("f")
                page.keyboard.down("f")  # Auto-repeat must not flip back.
                page.keyboard.up("f")
                page.keyboard.press("Space")
                expect(page.locator("#finish")).to_be_disabled()
                page.keyboard.press("c")
                corner_cursor = page.locator("#canvas").evaluate("c => getComputedStyle(c).cursor")
                page.click("#tool-edge")
                page.click("#tool-corner")
                expect(page.locator("#canvas")).to_have_css("cursor", corner_cursor)
            else:
                page.click("#finish")
                page.click("#tool-corner")
            mark(.28, .58)
            if width > 600:
                page.click("#tool-polygon")
                for p in [(.42, .45), (.5, .48), (.46, .5)]:
                    mark(*p)
                page.keyboard.press("Space")
                expect(page.locator("#finish")).to_be_disabled()
            page.click("#tool-ignore")
            mark(.38, .42)
            mark(.48, .29)
            mark(.59, .37)
            page.click("#finish")
            page.click("#save")
            expect(page.locator("#message")).to_contain_text("已保存")
            page.click("#next")
            expect(page.locator("#count")).to_have_text("2 / 2")
            page.click("#prev")
            expect(page.locator("#count")).to_have_text("1 / 2")
            assert pixels() != baseline
            page.screenshot(path=str(out / f"{width}.png"))
            if width > 600:
                page.focus("#canvas")
                page.keyboard.press("r")
            else:
                page.click("#tool-erase_polygon")
            for p in [( .2,.4), (.5,.25), (.6,.7)]:
                mark(*p)
            if width > 600:
                page.keyboard.press("Space")
            else:
                page.click("#finish")
            page.click("#undo")
            page.click("#redo")
            with page.expect_request("**/save") as review:
                page.click("#review")
            expect(page.locator("#status")).to_have_text("已审核")
            if width > 600:
                shapes = review.value.post_data_json["shapes"]
                assert [s["type"] for s in shapes] == [
                    "eraser", "edge", "corner", "polygon", "polygon", "erase_polygon"
                ]
                assert shapes[1]["side"] == -1 and len(shapes[1]["points"]) == 3
                assert len(shapes[-1]["points"]) == 3 and shapes[-1]["layer"] == "all"
            assert not errors, errors
            assert data.validate(Path(tmp)) == 2
            print(width, "pixels", pixels(), "validated", flush=True)
            page.close()
        browser.close()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/web_check"))
    parser.add_argument("--chrome", default="/usr/bin/google-chrome")
    args = parser.parse_args()
    run(args.out, args.chrome)
