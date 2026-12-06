"""Connected-digit speech recognition with CTC, built on the Free Spoken Digit Dataset."""

__version__ = "2.0.0"

SAMPLE_RATE = 8000
BLANK = 0
# label 0 is the CTC blank, digits 0..9 map to labels 1..10
NUM_CLASSES = 11


def digits_to_labels(digits):
    return [d + 1 for d in digits]


def labels_to_digits(labels):
    return [lab - 1 for lab in labels if lab != BLANK]
