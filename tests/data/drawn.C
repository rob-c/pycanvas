// Pictures drawn in pads, as ROOT's TASImage puts them there.
void drawn()
{
   auto c = new TCanvas("c", "c", 640, 480);
   c->Divide(4, 3, 0.002, 0.002);
   const char *options[] = {"", "x", "t", "t3,5,#80ff8040", "", "", "", "", "", "", "", "x"};
   for (int i = 0; i < 12; i++) {
      c->cd(i + 1);
      TASImage *p;
      if (i < 8 || i == 11) p = (TASImage *)TImage::Open("flower.png");
      else {
         p = (TASImage*)TImage::Create();
         double v[60];
         for (int k = 0; k < 60; k++) v[k] = k * k / 7. - 100;
         p->SetImage(v, 10, 6);
      }
      p->SetImageQuality((TAttImage::EImageQuality)(i % 4));
      if (i == 4) gPad->SetMargin(0.2, 0.1, 0.15, 0.05);
      if (i == 5) p->SetConstRatio(kFALSE);
      if (i == 6) p->Zoom(5, 4, 20, 11);
      if (i == 7) p->Scale(33, 20);
      if (i == 9) { gPad->SetMargin(0.05, 0.35, 0.1, 0.1); p->SetConstRatio(kFALSE); }
      if (i == 10) p->SetPaletteEnabled(kFALSE);
      p->Draw(options[i]);
   }
   c->SaveAs("drawn.png");
}
