"""PDF yükleme, parçalama, yerel gömme ve anlamsal arama (RAG)."""

import os as _os

# Küçük vektör işlemleri için çok iş parçacıklı BLAS gerekmez; çok çekirdekli makinelerde OpenBLAS'ın
# iş parçacığı başına bellek ayırması (özellikle Ollama ile aynı anda) "Memory allocation failed" hatasına
# yol açabiliyor. Kullanıcı açıkça ayarladıysa dokunulmaz.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    _os.environ.setdefault(_var, "2")
