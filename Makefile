.PHONY: setup data run label test
setup:
	python -m pip install -r requirements.txt
data:
	kaggle datasets download -d snehaanbhawal/resume-dataset -p data/raw --unzip
	kaggle datasets download -d arshkon/linkedin-job-postings -f postings.csv -p data/raw --unzip
run:
	@test -f data/raw/postings.csv && { test -f data/raw/Resume/Resume.csv || test -f data/raw/Resume.csv; } || $(MAKE) data
	python -m src.run
label:
	python -m src.label
test:
	python -m pytest -q
