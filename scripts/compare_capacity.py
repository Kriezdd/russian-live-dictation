"""Train sequentially on the shared feature cache, then evaluate both branches."""
from concurrent.futures import ProcessPoolExecutor

from scripts.evaluate_refinement import PACKAGE, evaluate
from scripts.refine_acoustic import main as train


if __name__ == "__main__":
    for mix in (32, 64):
        print("Starting", mix, flush=True)
        train(PACKAGE, PACKAGE.with_name(f"ru-gmm-20h-{mix}-continued"), mix)
    with ProcessPoolExecutor(2) as pool:
        jobs = [pool.submit(evaluate, mix, False, continued=True) for mix in (32, 64)]
        for job in jobs:
            job.result()
