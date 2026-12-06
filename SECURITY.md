# Security

If you find a security problem, please email aranyaghoshriku2801@gmail.com instead of opening a public issue.

The web demo (`python -m speechrec.serve`) is meant for local use. It binds to 127.0.0.1 by default, has no authentication and keeps nothing on disk: each uploaded WAV is decoded in memory and discarded. Uploads are capped at 10 MB. If you put it on a public host, add authentication and rate limiting in front of it.

Checkpoints are loaded with `torch.load(..., weights_only=False)` because they store the training config next to the weights. Only load checkpoints you trust.
