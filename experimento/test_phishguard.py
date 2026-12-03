import unittest
from unittest.mock import patch
from phishguard_local import analyze, validate_url


class OfflineTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(validate_url("example.test"), "https://example.test")

    def test_invalid(self):
        for value in [
            "",
            "ftp://example.test/a",
            "https://example.test:abc",
            "https://[invalid",
            "https://exa mple.test",
            "x\n",
            "x" * 8193,
        ]:
            with self.subTest(value=value[:40]):
                with self.assertRaises(ValueError):
                    validate_url(value)

    def test_offline(self):
        with patch(
            "socket.socket.connect", side_effect=AssertionError("Rede proibida")
        ), patch("socket.getaddrinfo", side_effect=AssertionError("DNS proibido")):
            result = analyze("https://example.test/login")
        self.assertTrue(0 <= result["score_nao_calibrado"] <= 1)
        self.assertIn("simulada", " ".join(result.keys()))


class AmpliadoTests(unittest.TestCase):
    """Versão atual do protótipo (modelo do conjunto ampliado)."""

    def test_validacao(self):
        from phishguard_ampliado import validate_url
        self.assertEqual(validate_url("example.test"), "https://example.test")
        for value in ["", "ftp://example.test/a", "https://exa mple.test", "x" * 8193]:
            with self.subTest(value=value[:40]):
                with self.assertRaises(ValueError):
                    validate_url(value)

    def test_offline_e_sinais(self):
        from phishguard_ampliado import analyze
        with patch(
            "socket.socket.connect", side_effect=AssertionError("Rede proibida")
        ), patch("socket.getaddrinfo", side_effect=AssertionError("DNS proibido")):
            result = analyze("https://example.test/")
        self.assertTrue(0 <= result["score_nao_calibrado"] <= 1)
        self.assertIn(result["acao_simulada"], ("encaminhar_para_revisao", "sem_alerta_modelo"))
        self.assertTrue(any("Sem caminho" in s for s in result["sinais_auxiliares"]))


if __name__ == "__main__":
    unittest.main()
