// Axes with names for bins, and titles that find their own distance, 320 by 240 pixels each, one
// above the other in named.png. Run by: root -b -q named.C, and pasted together in this order.
const int N = 10;
const char *NAMES[6] = {"one", "c_{Hq}", "three", "a rather long name", "", "six"};
const char *TURNS[N] = {"", "h", "v", "u", "d", "", "", "", "", ""};
TH1 *made(int k) {
   int nx = k == 5 ? 60 : 6;
   TH1 *h = k == 6 ? (TH1 *)new TH2D("h6", ";across;upward", 3, 0, 3, 3, -1, 1)
                   : new TH1D(Form("h%d", k), ";across;upward", nx, 0, nx);
   if (k == 6) {
      for (int i = 1; i < 4; i++) for (int j = 1; j < 4; j++) h->SetBinContent(i, j, i * 0.37 - j * 0.21);
      for (int i = 1; i < 4; i++) h->GetYaxis()->SetBinLabel(i, NAMES[i]);
      h->SetMarkerSize(2.5);
   } else for (int i = 1; i <= nx; i++) h->SetBinContent(i, k == 8 ? i * 3e6 : i * 1234.5);
   if (k < 8) for (int i = 1; i <= 6; i++) if (i <= h->GetNbinsX()) h->GetXaxis()->SetBinLabel(i, NAMES[i - 1]);
   if (TURNS[k][0]) h->LabelsOption(TURNS[k], "X");
   if (k == 7) h->GetXaxis()->SetRange(2, 4);
   h->SetTitle("");
   return h;
}
void named() {
   gStyle->SetOptStat(0);
   gStyle->SetPaintTextFormat("5.2f");
   for (int k = 0; k < N; k++) {
      TCanvas *c = new TCanvas(Form("c%d", k), "", 324, 268);
      c->SetCanvasSize(320, 240);
      c->SetLeftMargin(0.2); c->SetRightMargin(0.2);
      if (k == 7) c->SetTicks(2, 2);
      if (k == 9) c->SetLogy();
      made(k)->Draw(k == 6 ? "col text" : "");
      c->SaveAs(Form("named-%d.png", k));
   }
}
