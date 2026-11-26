from previsao.graficos import main


def test_gera_os_graficos_a_partir_de_saidas(tmp_path):
    main(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "01_metodos.png", "02_previsao.png", "03_estoque.png"]
