"""End-to-end entry point for Part 2: pipeline -> feature engineering -> visualisations.
Usage (from part2_python/):
    python run_all.py            # INFO and above -> console + pipeline.log
    python run_all.py --debug    # also logs DEBUG intermediate values (quartile thresholds, scaling parameters, ...)
"""
import argparse
import logging
import sys
from pathlib import Path

from log_config import setup_logging

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the full Part 2 workflow")
    parser.add_argument("--debug", action="store_true", help="enable DEBUG-level logging")
    parser.add_argument("--log-file", type=Path, default=HERE / "pipeline.log")
    args = parser.parse_args(argv)
    setup_logging(args.log_file, debug=args.debug)            # the only place handlers are attached for this workflow

    import pipeline, feature_engineering, visualizations      # imported after logging is configured
    try:
        logger.info("=== Stage 1/3: data pipeline ===")
        clean = pipeline.run_pipeline()
        logger.info("=== Stage 2/3: feature engineering ===")
        features = feature_engineering.engineer_features(clean)
        features.to_csv(feature_engineering.FEATURES_CSV, index=False)
        logger.info("Saved engineered features to %s", feature_engineering.FEATURES_CSV.relative_to(HERE))
        logger.info("=== Stage 3/3: visualisations ===")
        visualizations.make_all_figures(features)
    except pipeline.PipelineError:
        logger.error("Workflow aborted: see traceback above", exc_info=False)
        return 1
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Workflow aborted: %s", exc, exc_info=True)
        return 1
    logger.info("All stages finished successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
