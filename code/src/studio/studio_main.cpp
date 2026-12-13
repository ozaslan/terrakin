#include "tkp/studio/main_window.hpp"
#include "tkp/studio/theme.hpp"

#include <QApplication>
#include <QCoreApplication>
#include <QGuiApplication>
#include <QStyleFactory>
#include <QSurfaceFormat>

#include <iostream>
#include <string>

int main(int argc, char** argv) {
  // Prefer native Wayland EGL when running inside a Wayland session so Mesa uses the
  // hardware Intel UHD 620 / discrete GPU instead of falling back to XWayland GLX llvmpipe.
  if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM") &&
      !qEnvironmentVariableIsEmpty("WAYLAND_DISPLAY")) {
    qputenv("QT_QPA_PLATFORM", "wayland");
  }

  // Sharp HiDPI & pixel-exact font/pixmap rendering across resizes and monitors.
  QCoreApplication::setAttribute(Qt::AA_EnableHighDpiScaling);
  QCoreApplication::setAttribute(Qt::AA_UseHighDpiPixmaps);
  QGuiApplication::setHighDpiScaleFactorRoundingPolicy(
      Qt::HighDpiScaleFactorRoundingPolicy::PassThrough);

  // Request OpenGL 3.3 Core Profile with opaque RGB + 24-bit depth + 8-bit stencil and vsync.
  QSurfaceFormat fmt;
  fmt.setVersion(3, 3);
  fmt.setProfile(QSurfaceFormat::CoreProfile);
  fmt.setRedBufferSize(8);
  fmt.setGreenBufferSize(8);
  fmt.setBlueBufferSize(8);
  fmt.setAlphaBufferSize(0);
  fmt.setDepthBufferSize(24);
  fmt.setStencilBufferSize(8);
  fmt.setSwapBehavior(QSurfaceFormat::DoubleBuffer);
  fmt.setSwapInterval(1);
  QSurfaceFormat::setDefaultFormat(fmt);

  QApplication app(argc, argv);
  app.setApplicationName("TerraKin Point Cloud Studio");
  app.setStyle(QStyleFactory::create("Fusion"));

  tkp::studio::applyApplicationTheme(app, tkp::studio::ThemeMode::LightEngineering);

  tkp::studio::MainWindow win;
  if (win.shouldStartMaximized()) {
    win.showMaximized();
  } else {
    win.show();
  }

  if (argc >= 2) {
    const std::string input_path = argv[1];
    if (!win.openFile(input_path)) {
      std::cerr << "[tkp_studio] Warning: failed to open initial path: " << input_path << '\n';
    }
  }

  return app.exec();
}
