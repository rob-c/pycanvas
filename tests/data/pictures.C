// Every operation of pycanvas.picture as ROOT's TASImage does it, on two small pictures:
// run in a directory with them, crowd.png and an empty out, whose PNGs pictures.npz holds.
TImage *opened(const char *name, int quality)
{
   TImage *picture = TImage::Open(name);
   picture->SetImageQuality((TAttImage::EImageQuality)quality);
   return picture;
}

void keep(TImage *picture, const char *name) { picture->WriteImage(Form("out/%s.png", name)); }

void merged(int quality)
{
   const char *ways[] = {"add", "alphablend", "allanon", "colorize", "darken", "diff", "hue",
                         "lighten", "overlay", "saturate", "screen", "sub", "tint", "value"};
   for (auto way : ways) {
      TImage *below = opened("flower.png", quality), *above = opened("seen.png", quality);
      above->Flip(180);
      below->Merge(above, way, 5, -4);
      keep(below, Form("merge_%s_%d", way, quality));
   }
}

void shaded(int quality)
{
   for (int angle : {0, 45, 90, 135, 180, 225, 270, 315}) {
      TImage *picture = opened("flower.png", quality);
      picture->Gradient(angle, "#FF0000 #00FF00 #220000FF", nullptr, 2, 3, 14, 20);
      picture->Gradient(angle, "#123456 #89ABCD #010203", "0.1 0.2 1", 18, 3, 20, 14);
      keep(picture, Form("gradient_%d_%d", angle, quality));
   }
   TImage *picture = opened("flower.png", quality);
   picture->Bevel(1, 2, 14, 18, "#ffffffff", "#fe000000", 3, false);
   picture->Bevel(18, 4, 16, 5, "#80ff8040", "#fe002040", 2, true);
   keep(picture, Form("bevel_%d", quality));
}

void sized(int quality)
{
   int sizes[][2] = {{7, 5}, {40, 9}, {41, 31}, {55, 45}, {79, 59}, {99, 80}, {45, 125}, {1, 1}, {130, 2}};
   for (auto &size : sizes) {
      TImage *picture = opened("seen.png", quality);
      picture->Scale(size[0], size[1]);
      keep(picture, Form("scale_%d_%d_%d", size[0], size[1], quality));
   }
   int from[][2] = {{1, 2}, {2, 3}, {3, 4}};
   for (auto &size : from) {
      TImage *picture = opened("flower.png", quality);
      picture->Crop(12, 10, size[0], size[1]);
      picture->Scale(size[0] * 7, size[1] * 5);
      keep(picture, Form("grown_%d_%d_%d", size[0], size[1], quality));
   }
}

void pictures()
{
   gROOT->SetBatch();
   merged(2);
   for (int quality : {0, 2, 3})
      sized(quality);
   for (int quality : {1, 2, 3})
      shaded(quality);
   int changes[][5] = {{0, 40, 40, 0, 0}, {300, 90, -30, 20, -10}, {10, 200, 300, -20, 10}, {120, 60, 90, 0, 30}};
   for (int at = 0; at < 4; ++at) {
      int *c = changes[at];
      TImage *picture = opened("flower.png", 2);
      picture->HSV(c[0], c[1], c[2], c[3], c[4]);
      keep(picture, Form("hsv_%d", at));
   }
   for (int angle : {90, 180, 270}) {
      TImage *picture = opened("seen.png", 2);
      picture->Flip(angle);
      keep(picture, Form("flip_%d", angle));
   }
   for (int over : {0, 1}) {
      TImage *picture = opened("seen.png", 2);
      picture->Mirror(over);
      keep(picture, Form("mirror_%d", over));
   }
   TImage *picture = opened("flower.png", 2);
   picture->Tile(90, 70);
   keep(picture, "tile");
   // What is out of the ordinary: no hard edge, two colours in one place and none in order, a
   // picture of one row, one laid where there is nothing, and one widened by half.
   picture = opened("flower.png", 2);
   picture->Bevel(4, 5, 20, 16, "#ff8040", "#002040", 0, false);
   keep(picture, "odd_edge");
   picture = opened("flower.png", 2);
   picture->Gradient(0, "#FF0000 #00FF00 #0000FF #FFFF00", "0.6 0.3 0.3 1", 0, 0, 40, 30);
   keep(picture, "odd_stops");
   picture = opened("flower.png", 3);
   picture->Crop(0, 12, 40, 1);
   picture->HSV(0, 200, 40, 10, 10);
   keep(picture, "odd_row");
   picture = opened("flower.png", 2);
   picture->Merge(opened("seen.png", 2), "add", 50, 50);
   keep(picture, "odd_place");
   picture = opened("flower.png", 2);
   picture->Crop(12, 10, 3, 5);
   picture->Scale(5, 5);
   keep(picture, "odd_width");
   auto canvas = new TCanvas("canvas", "", 200, 200);
   canvas->SetCanvasSize(90, 70);
   canvas->SetMargin(0, 0, 0, 0);
   picture = opened("flower.png", 2);
   picture->SetConstRatio(kFALSE);
   picture->Draw("T10,7,#ffff00");
   canvas->Print("out/odd_tint.png");
   picture = opened("flower.png", 2);
   picture->Crop(3, 4, 10, 9);
   keep(picture, "crop");
   picture = opened("flower.png", 2);
   picture->FillRectangle("#FF00FF", 2, 22, 5, 4);
   picture->FillRectangle("#80FF00FF", 12, 22, 5, 14);
   picture->DrawLine(1, 10, 10, 1, "#0000ff", 4);
   picture->DrawLine(20, 1, 30, 20, "#00ff00", 1);
   picture->DrawLine(38, 1, 30, 25, "#8000ff00", 1);
   keep(picture, "drawn");
   for (auto name : {"seen", "crowd"})
      opened(Form("%s.png", name), 2)->WriteImage(Form("out/%s.xpm", name));
   picture = opened("seen.png", 2);
   picture->Crop(0, 0, 4, 3);
   picture->WriteImage("out/clear.xpm");
   for (auto kind : {"xpm", "gif", "bmp", "tiff", "jpg"})
      opened("flower.png", 2)->WriteImage(Form("out/flower.%s", kind));
}
