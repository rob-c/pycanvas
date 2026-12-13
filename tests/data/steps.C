// Histograms of one dimension by their options, and stacks of them, 320 by 240 pixels each and
// without a letter in them, one above the other in steps.png. Run by: root -b -q steps.C, and
// pasted together in this order.
TH1D *made(const char *name, int seed, double low = 0, double high = 8) {
   TH1D *h = new TH1D(name, "", 8, low, high);
   for (int i = 1; i <= 8; i++) h->SetBinContent(i, 2 + (i * seed) % 5);
   h->GetXaxis()->SetLabelSize(0); h->GetYaxis()->SetLabelSize(0);
   h->SetLineColor(2 * seed + 1); h->SetFillColor(2 * seed); h->SetMarkerStyle(1);
   return h;
}
const int ALONE = 9, STACKS = 8;
const char *OPTIONS[ALONE + STACKS] = {"hist", "hist", "hist", "hist e", "e hist", "hist l", "hist p", "bar", "e b",
                                       "", "hist", "nostack", "nostackb", "hist", "hist", "hist", "e"};
void alone(TCanvas *c, int k) {
   TH1D *h = made(Form("h%d", k), k == 4 || k == 8 ? 3 : 1);
   h->SetMinimum(0);
   if (k == 4 || k == 8) h->SetFillColor(0);
   if (k == 2) h->GetXaxis()->SetRange(3, 6);
   if (k == 7 || k == 8) { h->SetBarWidth(0.7); h->SetBarOffset(0.2); }
   h->Draw(OPTIONS[k]);
   if (k == 1) { made("inside", 3, -1, 7)->Draw("hist same"); }
}
void piled(TCanvas *c, int k) {
   THStack *s = new THStack(Form("s%d", k), "");
   for (int i = 1; i <= 3; i++) {
      TH1D *h = made(Form("h%d%d", k, i), i);
      if (k == 9) h->Sumw2();
      s->Add(h, k != 10 || i == 1 ? "" : i == 2 ? "e" : "l");
   }
   if (k == 13) c->SetLogy();
   gStyle->SetLabelSize(0, "xy");
   s->Draw(OPTIONS[k]);
   if (k == 14) s->GetXaxis()->SetRange(3, 6);
   if (k == 15) { s->SetMinimum(3); s->SetMaximum(9); }
}
void steps() {
   gStyle->SetOptStat(0);
   for (int k = 0; k < ALONE + STACKS; k++) {
      TCanvas *c = new TCanvas(Form("c%d", k), "", 324, 268);
      c->SetCanvasSize(320, 240);
      if (k < ALONE) alone(c, k); else piled(c, k);
      c->SaveAs(Form("steps-%d.png", k));
   }
}
