"""The public endpoint for the demo page's "write a fresh poem" button.

    modal deploy modal_app.py      # the private GPU classes (must be deployed first)
    modal deploy modal_live.py     # this file: makes POST https://<workspace>--coloroflanguage-live-live.modal.run/poem public
    modal app stop coloroflanguage-live                      # take the public endpoint down
    modal run modal_live.py::switch --enabled false          # or pause it without redeploying
    modal run modal_live.py::status                          # today's estimated spend

It is a separate app from modal_app.py on purpose: nothing here holds a GPU or a credential, and
stopping it removes the only public way in. Every limit is in colorlang/gate.py. The front door
is one small CPU container; if it is hammered all day it costs roughly 40 cents, and the GPU
behind it is capped at DAILY_USD per day.
"""
import modal

DAILY_USD = 2.0
WAIT_SECONDS = 75      # a poem normally takes about 35 s from a cold start; past this, assume no GPU is free
# http as well: GitHub Pages serves a project page over plain http unless HTTPS is enforced for that repo
ORIGINS = [f"{scheme}://{host}" for scheme in ("https", "http") for host in ("www.elibpollock.com", "elibpollock.com")]

app = modal.App("coloroflanguage-live")
store = modal.Dict.from_name("colorlang-live", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]").add_local_python_source("colorlang")


@app.function(image=image, cpu=0.25, memory=512, max_containers=1, scaledown_window=10, timeout=200)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def live():
    from colorlang.gate import Busy, build_app

    poet = modal.Cls.from_name("coloroflanguage", "Poet")(model="gemma-2-2b-it")

    def write(hex_color, strength, seed):
        call = poet.write.spawn(hex_color, strength, seed)
        try:
            return call.get(timeout=WAIT_SECONDS)
        except (TimeoutError, modal.exception.TimeoutError):
            call.cancel()                       # do not let it run on a GPU after the visitor has been turned away
            raise Busy()

    return build_app(store, write, origins=ORIGINS, daily_usd=DAILY_USD)


@app.local_entrypoint()
def switch(enabled: bool = True):
    store["enabled"] = enabled
    print("fresh poems are", "on" if enabled else "off")


@app.local_entrypoint()
def status():
    from datetime import datetime, timezone

    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    print(f"enabled: {store.get('enabled', True)}; estimated GPU spend today ({day} UTC): ${store.get('spend:' + day, 0.0):.2f} of ${DAILY_USD:.2f}")
