// The formulas test_maths.py draws again: every one in STIX alone, which matplotlib ships as
// ROOT does, so that no other font is in the picture. Run with root -b -q -l maths.C.
void one(double x, double y, double size, double angle, int align, int font, const char *text)
{
   TMathText pen;
   pen.SetTextSize(size);
   pen.SetTextAngle(angle);
   pen.SetTextAlign(align);
   pen.SetTextFont(font);
   pen.DrawMathText(x, y, text);
}

void maths()
{
   TCanvas c("c", "", 400, 400);
   one(0.02, 0.98, 0.07, 0, 13, 42, "\\sum_{\\mathbb{N}}^{\\mathbb{Z}} \\left( {\\mathbb{A} \\over \\mathbb{B}} \\right)^\\mathbb{2}");
   one(0.98, 0.98, 0.07, 0, 33, 42, "\\sqrt{\\mathbb{R}} \\root \\infty \\of{\\mathbb{C}^\\mathbb{2}} \\sqrt{\\mathbb{A} \\over \\mathbb{B}}");
   one(0.50, 0.66, 0.07, 0, 22, 42, "\\left\\{ \\left[ {\\mathbb{A} \\atop \\mathbb{B}} \\over {\\mathbb{C} \\atop \\mathbb{D}} \\right] \\over \\sqrt{\\mathbb{E} \\over {\\mathbb{F}_\\mathbb{1} \\over \\mathbb{G}}} \\right\\}");
   one(0.02, 0.40, 0.06, 0, 11, 42, "\\mathscr{L} \\subset \\mathfr{A} \\ge \\mathsf{B} \\to \\infty \\quad \\mathbb{R} \\not\\equiv \\^\\mathbb{R}_\\mathbb{1} \\, \\vec\\mathbb{v}^\\mathbb{2}");
   one(0.98, 0.28, 22, 0, 31, 43, "\\oint_\\mathbb{S}^\\mathbb{T} \\prod_\\mathbb{k} \\bigcup \\! \\mathbb{h} \\otimes \\mathbb{k}_\\mathbb{1}^\\mathbb{2}");
   one(0.10, 0.04, 0.06, 35, 11, 42, "\\sqrt{\\mathbb{P} \\over \\mathbb{Q}} \\approx \\frac{\\partial \\mathbb{f}}{\\partial \\mathbb{t}}");
   one(0.50, 0.16, 0.06, 0, 12, 42, "\\left( {\\left( {\\left( {\\mathbb{A} \\over \\mathbb{B}} \\over \\mathbb{C} \\right)} \\over \\mathbb{D} \\right)} \\over \\mathbb{E} \\right)");
   c.Print("maths.png");
}
