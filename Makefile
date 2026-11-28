.PHONY: all part1 part2 part3 notebooks test serve docker
all: part1 part2 part3 notebooks
part1: ; cd part1_data_analytics && python load_to_sqlite.py && python run_sql_analysis.py && python stats_probability.py && python powerbi_prep_and_answers.py
part2: ; cd part2_python && python run_all.py
part3: ; cd part3_machine_learning && bash run_part3.sh
notebooks: ; python tools/build_notebooks.py && python tools/run_notebooks.py
test: ; cd part2_python && python -m pytest -q tests && cd ../part3_machine_learning && python -m unittest discover -s tests
serve: ; cd part3_machine_learning && python deployment/app.py
docker: ; docker build -t traffic-api . && docker run --rm -p 5000:5000 traffic-api
