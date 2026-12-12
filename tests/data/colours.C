// Colour plots and their scales, 320 by 240 pixels each and without a letter in them, one above
// the other in colours.png. Run by: root -b -q colours.C, and pasted together in this order.
const int N = 15;
const char *OPTIONS[N] = {"col", "colz", "colz", "colz", "colz", "colz cjust", "colz", "colz", "colz",
                          "col", "col", "contz", "cont1", "cont4z", "colz"};
TH2 *made(int k) {
   int nx = k == 9 ? 400 : 8, ny = 6;
   TH2 *h = k == 8 ? (TH2 *)new TProfile2D(Form("h%d", k), "", nx, 0, 8, ny, 0, 6) : new TH2D(Form("h%d", k), "", nx, 0, 8, ny, 0, 6);
   for (int i = 1; i <= nx; i++) for (int j = 1; j <= ny; j++) {
      double v = (i * 7 + j * 3) % 11;
      if (k == 3) v -= 3;
      if (k == 7) v = 4;
      if (k >= 11 && k <= 13) v = 10 - 0.5 * ((i - 4.2) * (i - 4.2) + (j - 3.1) * (j - 3.1));
      if (k == 8) { if (v > 2) ((TProfile2D *)h)->Fill(i - 0.5, j - 0.5, v - 5); }
      else if (v != 0) h->SetBinContent(i, j, v);
   }
   TAxis *axes[3] = {h->GetXaxis(), h->GetYaxis(), h->GetZaxis()};
   for (TAxis *axis : axes) axis->SetLabelSize(0);
   double user[3] = {2, 5, 8};
   if (k == 4) h->SetContour(3, user);
   if (k == 5 || k == 11 || k == 12) h->SetContour(6);
   if (k == 14) h->GetXaxis()->SetRange(3, 6);
   return h;
}
void colours() {
   gStyle->SetOptStat(0);
   for (int k = 0; k < N; k++) {
      TCanvas *c = new TCanvas(Form("c%d", k), "", 324, 268);
      c->SetCanvasSize(320, 240);
      if (k == 2) c->SetLogz();
      TH2 *h = made(k);
      h->Draw(OPTIONS[k]);
      if (k == 10) { TH2 *over = made(0); over->SetName("over"); over->Scale(2); over->Draw("col same"); }
      if (k == 6) {
         c->Update();
         TPaletteAxis *scale = (TPaletteAxis *)h->GetListOfFunctions()->FindObject("palette");
         scale->SetX1NDC(0.1); scale->SetX2NDC(0.9); scale->SetY1NDC(0.91); scale->SetY2NDC(0.95);
         c->Modified();
      }
      c->SaveAs(Form("colours-%d.png", k));
   }
}
