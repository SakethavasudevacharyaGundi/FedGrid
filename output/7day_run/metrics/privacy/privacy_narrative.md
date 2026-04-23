# Privacy Narrative

Centralized training would require sharing 604,800 raw power readings (~2.307 MB as float32).

Federated learning shares model weights only: 3,558 parameters (~13.898 KB one-way per client per round).

With 3 clients and 25 rounds, total FL communication is ~2.036 MB (up+down).
