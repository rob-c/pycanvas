// Legos and surfaces, 320 by 240 pixels each and without a letter in them, one above the other
// in surfaces.png. Run by: root -b -q surfaces.C, and pasted together in this order. The
// digits are the pad's: 1 a filled frame, 2 seen from below and behind, 4 logarithmic.
struct Case { const char *option; int pad; };
const Case CASES[] = {
   {"surf", 0}, {"surf1", 0}, {"surf2", 2}, {"surf3", 1}, {"surf4", 0}, {"surf4", 3}, {"surf6", 0}, {"surf7", 2},
   {"lego", 1}, {"lego1", 0}, {"lego2", 2}, {"lego3", 0}, {"lego4", 1}, {"lego9", 0}, {"surf1z", 4}, {"lego2z", 4},
   {"surf1 fb bb", 0}, {"lego2 0", 1}, {"lego1 told", 0}, {"surf2 told", 0}, {"lego2 many", 0},
   {"surf1 over", 0}, {"surf over", 1}, {"lego1 over", 1}};
void surfaces() {
   gStyle->SetOptStat(0);
   double user[4] = {1, 2, 5, 8};
   int k = 0;
   for (const Case &one : CASES) {
      TCanvas *c = new TCanvas(Form("c%d", k), "", 324, 268);
      c->SetCanvasSize(320, 240);
      if (one.pad & 1) c->SetFrameFillColor(5);
      if (one.pad & 2) { c->SetTheta(-25); c->SetPhi(130); }
      if (one.pad & 4) { c->SetLogx(); c->SetLogy(); c->SetLogz(); }
      TH2D *h = new TH2D(Form("h%d", k), "", 7, -1, 6, 6, 1, 7), *over = nullptr;
      for (int i = 1; i <= 7; i++) for (int j = 1; j <= 6; j++) h->SetBinContent(i, j, (i * 7 + j * j * 3) % 11);
      TAxis *axes[3] = {h->GetXaxis(), h->GetYaxis(), h->GetZaxis()};
      for (TAxis *axis : axes) axis->SetLabelSize(0);
      h->SetLineColor(2); h->SetFillColor(861);
      TString option(one.option);
      if (option.Contains("told")) h->SetContour(4, user);
      if (option.Contains("many")) h->SetContour(120);
      bool twice = option.Contains("over");
      option.ReplaceAll("told", ""); option.ReplaceAll("many", ""); option.ReplaceAll("over", "");
      h->Draw(option);
      if (twice) { over = (TH2D *)h->Clone("over"); over->Scale(0.5); over->SetBinContent(3, 3, 9); over->SetLineColor(4); over->Draw(option + " same"); }
      c->SaveAs(Form("surfaces-%d.png", k++));
   }
}
