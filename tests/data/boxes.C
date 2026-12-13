// BOX and BOX1, 320 by 240 pixels each and without a letter in them, one above the other in
// boxes.png. Run by: root -b -q boxes.C, and pasted together in this order.
const int N = 12;
TH2D *made(int k, const char *name) {
   int nx = k == 1 || k == 11 ? 90 : 8, ny = k == 1 || k == 11 ? 90 : 6;
   TH2D *h = new TH2D(name, "", nx, 0, 4, ny, 0, 3);
   double least = k == 2 || k == 10 ? -4 : k == 3 ? 1 : k == 12 ? 3 : 0;
   for (int i = 1; i <= nx; i++) for (int j = 1; j <= ny; j++) {
      double v = least + (i * 7 + j * 5) % 11;
      if (k == 11) v = i % 3 || j % 3 ? 0 : i + j == 6 ? 30 : (i / 3 + j / 3) % 4;
      h->SetBinContent(i, j, v);
   }
   TAxis *axes[3] = {h->GetXaxis(), h->GetYaxis(), h->GetZaxis()};
   for (TAxis *axis : axes) axis->SetLabelSize(0);
   h->SetLineColor(k == 12 ? 2 : 4);
   if (k == 4 || k == 5 || k == 10) h->SetFillColor(k == 4 ? 5 : 4);
   if (k == 6) h->SetLineWidth(3);
   if (k == 7) { h->GetXaxis()->SetRange(3, 6); h->SetMaximum(7); }
   if (k == 8) h->SetMinimum(3);
   return h;
}
void boxes() {
   gStyle->SetOptStat(0);
   for (int k = 0; k < N; k++) {
      TCanvas *c = new TCanvas(Form("c%d", k), "", 324, 268);
      c->SetCanvasSize(320, 240);
      if (k == 3) c->SetLogz();
      made(k, Form("h%d", k))->Draw(k == 5 || k == 10 ? "box1" : "box");
      if (k == 9) made(12, "over")->Draw("box same");
      c->SaveAs(Form("boxes-%d.png", k));
   }
}
