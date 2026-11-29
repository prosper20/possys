"""Capture Chapter-4 screenshots of the running Streamlit app with Playwright.
Assumes `streamlit run src/ui/app.py --server.port 8501 --server.headless true`
is already up. Saves PNGs to screenshots/.
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / 'screenshots'
OUT.mkdir(exist_ok=True)
URL = 'http://localhost:8501'


def wait_idle(page, ms=2500):
    page.wait_for_timeout(ms)
    # streamlit shows a 'Running...' status while executing
    for _ in range(60):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(600)


def pick_demo(page, name):
    page.locator('[data-testid="stSelectbox"] input[role="combobox"]').first.click()
    page.wait_for_timeout(700)
    page.locator(f'[role="option"]:has-text("{name}")').first.click()
    wait_idle(page)


def run_assessment(page):
    page.get_by_role('button', name='Run credit assessment').click()
    wait_idle(page, 4000)


def shot(page, name, full=True):
    page.screenshot(path=OUT / name, full_page=full)
    print('saved', name)


def main():
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={'width': 1480, 'height': 940},
                          device_scale_factor=2)
        page.goto(URL)
        wait_idle(page, 5000)
        shot(page, '01_landing.png', full=False)

        # healthy merchant: full assessment incl. expanders
        pick_demo(page, 'healthy_fashion_lagos.csv')
        shot(page, '02_healthy_loaded.png', full=False)
        run_assessment(page)
        shot(page, '03_healthy_decision.png')
        for label in ['Contract features', 'Affordability working']:
            exp = page.locator(f'summary:has-text("{label}"), details:has-text("{label}") summary')
            if exp.count():
                exp.first.click()
                page.wait_for_timeout(700)
        wait_idle(page)
        shot(page, '04_healthy_explain.png')

        # rejected-rows expander
        rej = page.locator('summary:has-text("rejected rows")')
        if rej.count():
            rej.first.click(); page.wait_for_timeout(600)
            shot(page, '05_rejects.png')

        # gamed merchant
        pick_demo(page, 'gamed_spike_lagos.csv')
        run_assessment(page)
        shot(page, '06_gamed_review.png')

        # agent terminal
        pick_demo(page, 'agent_terminal_abuja.csv')
        run_assessment(page)
        shot(page, '07_agent_out_of_scope.png')

        # thin file
        pick_demo(page, 'thin_file_new_stall.csv')
        run_assessment(page)
        shot(page, '08_thin_insufficient.png')

        # micro kiosk: affordability decline
        pick_demo(page, 'micro_kiosk_ibadan.csv')
        run_assessment(page)
        shot(page, '10_micro_decline.png')

        # model performance tab
        page.get_by_text('Model performance').click()
        wait_idle(page)
        shot(page, '11_model_performance.png')

        # decision log tab
        page.get_by_text('Decision log & audit').click()
        wait_idle(page)
        shot(page, '09_decision_log.png')
        b.close()


if __name__ == '__main__':
    sys.exit(main())
