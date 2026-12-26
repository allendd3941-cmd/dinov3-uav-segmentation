# Build the paper:  make        (needs pdflatex, bibtex and latexmk; figures are read from ../fig)
main.pdf: main.tex references.bib
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C main.tex
	rm -f main.bbl

.PHONY: clean
