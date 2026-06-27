# Build the paper in both formats from the SHARED body.tex.
#
# Engine: tectonic (self-contained XeTeX; fetches acmart/article + the bibtex pass
# automatically in one invocation — no separate bibtex/biber step needed).
# Install: brew install tectonic
#
# Targets:
#   make acm     -> main_acm.pdf   (ACM sigconf, anonymous+review, for ICAIF)
#   make arxiv   -> main_arxiv.pdf (generic article, for arXiv)
#   make all     -> both
#   make clean   -> remove build artifacts

TECTONIC := tectonic

.PHONY: all acm arxiv clean

all: acm arxiv

acm: main_acm.tex body.tex abstract.tex refs.bib
	$(TECTONIC) main_acm.tex

arxiv: main_arxiv.tex body.tex abstract.tex refs.bib
	$(TECTONIC) main_arxiv.tex

clean:
	rm -f main_acm.pdf main_arxiv.pdf *.aux *.bbl *.blg *.log *.out
