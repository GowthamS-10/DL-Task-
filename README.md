Colab: Runtime -> Change runtime type -> T4 GPU.
Upload this folder (or git clone your repo), then run each line in a cell:
!pip install -q -r requirements.txt
!python 1_tokenizer_and_pipelines.py
!python 2_baseline_tfidf.py
!python 3_train_distilbert.py --epochs 2
!python 4_compare.py
!python test_api.py

Your own dataset (CSV with a text column and a label column):

!python 2_baseline_tfidf.py --csv data.csv --text-col review --label-col sentiment
!python 3_train_distilbert.py --csv data.csv --text-col review --label-col sentiment

Without --csv, a 4,000-review sample of the public IMDB dataset is used.

Run the API locally
!zip -r model.zip model        # in Colab, then download model.zip and unzip it next to app.py
uvicorn app:app --reload

Open http://127.0.0.1:8000/docs and try POST /predict with {"text": "great movie"}. An empty or blank text returns HTTP 422.

Decisions
Subset of data (4,000 rows): keeps training to a few minutes on a free GPU. Use --limit to change it.
Three-way split: the validation set is used for the per-epoch metrics during training; the test set is only used once at the end, so the final numbers are not tuned on.
Same split for both models: otherwise the comparison would not be fair.
max_length 256, 2 epochs, learning rate 2e-5: common, safe defaults for DistilBERT fine-tuning.
Metrics: accuracy and macro F1 (macro F1 treats every class equally, so it is not fooled by imbalanced classes).
Model loaded once: app.py loads the model in the FastAPI lifespan startup, so requests do not pay the loading cost.
422 for empty text: a Pydantic min_length=1 rule plus a blank-text check; FastAPI turns validation errors into HTTP 422.
model/ is git-ignored: the weights are about 250 MB and GitHub rejects files over 100 MB. Re-create them with 3_train_distilbert.py.
