// ROOT 6.40.04's ellipses, which test_pixels.py draws again: root -l -b -q ellipses.C
void ellipses()
{
   auto c = new TCanvas("c", "c", 800, 600);
   double shapes[6][9] = {{.2, .3, .15, .2, 0, 360, 0, 0, 1},   {.6, .5, .2, .1, 0, 360, 30, 0, 2},
                          {.8, .8, .01, .01, 0, 360, 0, 0, 1},  {.3, .75, .1, .15, 0, 90, 0, 0, 1},
                          {.8, .2, .1, .12, 20, 200, 0, 5, 1},  {.55, .85, .08, .08, 0, 360, 0, 3, 3}};
   for (int i = 0; i < 6; i++) {
      double *s = shapes[i];
      auto e = new TEllipse(s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
      e->SetFillColor(s[7]);
      e->SetFillStyle(s[7] ? 1001 : 0);
      e->SetLineStyle(1 + i % 2);
      e->SetLineWidth(s[8]);
      e->Draw();
   }
   c->SaveAs("ellipses.png");
}
