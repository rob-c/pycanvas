// What the pictures beside this are of: root -b -q -l pixels.C, with ROOT 6.40.04.
// Every marker style to 99, in rows of twenty at each size, and lines of every width,
// dash and direction. test_pixels.py draws the same and compares every pixel.
TCanvas *sheet()
{
   auto c = new TCanvas("c", "", 1004, 628); // 1000 by 600 pixels within its borders
   c->Range(0, 0, 1000, 600);
   return c;
}
void pixels()
{
   const char *names[] = {"tiny", "small", "default", "large", "clear"};
   double sizes[] = {0.3, 0.7, 1, 2.5, 1.5};
   for (int k = 0; k < 5; k++) {
      auto c = sheet();
      for (int s = 1; s <= 99; s++) {
         auto m = new TMarker(30 + 40 * ((s - 1) % 20), 570 - 40 * ((s - 1) / 20), s);
         m->SetMarkerSize(sizes[k]);
         m->SetMarkerColorAlpha(kBlack, k == 4 ? 0.5 : 1);
         m->Draw();
      }
      c->SaveAs(Form("markers-%s.png", names[k]));
   }
   auto c = sheet();
   for (int k = 0; k < 112; k++) {
      double x = 35 + 70 * (k % 14), y = 35 + 70 * (k / 14), turn = 0.41 * k, reach = 5 + 7 * k % 28;
      auto l = new TLine(int(x - reach * cos(turn)), int(y - reach * sin(turn)),
                         int(x + reach * cos(turn)), int(y + reach * sin(turn)));
      l->SetLineWidth(1 + k % 14 % 7);
      l->SetLineStyle(k % 14 < 7 ? 1 : 1 + k / 14 % 5);
      l->Draw();
   }
   c->SaveAs("lines.png");
}
