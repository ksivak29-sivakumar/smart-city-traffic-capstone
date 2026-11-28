#!/usr/bin/env bash
# Reproduces mini_app/demo_output.txt  (run from part2_python/)
run() { echo "\$ python -m mini_app.traffic_cli $*"; python -m mini_app.traffic_cli "$@" 2>&1; echo; }
run at --datetime "2017-05-10 17:00"
run peak --top 3 --day-type weekday
run compare
run recommend --day-type weekday --window 1 --earliest 6 --latest 20
run weather --condition Fog
run at --datetime "10/05/2017"          # malformed date -> clean ERROR, exit code 2
