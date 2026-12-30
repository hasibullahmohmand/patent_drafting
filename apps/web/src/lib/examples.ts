// Published inventions in plain words, written from the public Excel file. The patent itself is
// left out of the search, otherwise the program would only find the ready answer.
export interface Example {
  title: string;
  patent: string;
  text: string;
}

export const EXAMPLES: Example[] = [
  {
    "title": "Kelepçe düzeneği",
    "patent": "P0485",
    "text": "Uçağın dar bölgelerinde hidrolik hattı sabitlemek zor oluyor, bu yüzden iki parçalı bir kelepçe tasarladık. Gövdenin üzerinde bir eyleyici ve bir iletim hattı bulunuyor. İletim hattının içinden basınçlı akışkan geçiyor. Eyleyici bu akışkanı hareket ettiriyor. Birinci tutucu bir ucundan eyleyiciye bağlanıyor ve iletim hattını tutuyor. İkinci tutucu birinci tutucunun karşısına geliyor, iletim hattı ikisinin arasından geçiyor. İki tutucuyu bağlayıcı ile birleştiriyoruz. Tutucuların arasına yatak elemanı koyduk, esnek olduğu için hattı çizmiyor. Tutucuların üzerindeki flanş üst üste gelip kenetleniyor. Flanşın öbür tarafındaki uzantı eyleyiciden dışarı doğru çıkıyor ve tutucuların ağırlık merkezini koruyor. Tutucularda ayrıca birbirine geçen bir tırnak var, montajda kaymayı önlüyor."
  },
  {
    "title": "Akışkan tahliye sistemi",
    "patent": "P0257",
    "text": "Helikopterlerde pompa ile dişli arasındaki boşlukta yağ birikiyor ve bu yağ sızıntıya yol açıyor. Biriken yağı pompadan uzaklaştırıp hazneye geri göndermek istiyoruz. Ana mahfaza, motor ile rotor arasında duruyor ve güç aktaran elemanları içinde taşıyor. Birinci mahfazanın içinde ana şaft var. İkinci mahfaza birinci mahfazaya bağlı ve transmisyon grubunu barındırıyor. Pompa ana mahfazanın üzerinde duruyor, ana şaftı ve transmisyon grubunu yağlıyor. Pompanın çevresindeki flanş, ikinci mahfazayı ana mahfazaya bağlıyor. Flanş eğimli olduğu için yağı yönlendiriyor. Dişli pompadan dışarı doğru uzanıyor ve transmisyon grubuna güç veriyor. Dişlinin üzerine kanatçık ekledik, dişli dönünce kanatçık yağı savurarak flanştan uzaklaştırıyor. Kanatçığın ucundaki uzantı yağı pencereye doğru itiyor. Pencere flanşın üzerinde açıldı ve açıklığa bakıyor. Yağ pencereden geçip açıklıktan hazneye akıyor. Açıklık, birinci mahfaza ile ikinci mahfaza arasında kalıyor. Hazne en altta duruyor ve fazla yağı topluyor. Dişli flanşa bir somun ile takılıyor, istenince sökülebiliyor. Dişliyi ve somunu saran kanal, yağın dağılmadan akmasını sağlıyor. Haznenin içindeki sensör, yağdaki metal talaşını tespit ediyor."
  },
  {
    "title": "Ayarlanabilir ekipman montaj sistemi",
    "patent": "P0262",
    "text": "Helikopterin dışına takılan ölçüm cihazının açısını, parçayı yeniden üretmeden ayarlayabilmek istiyoruz. Gövdenin dışına bir ara parça takılıyor. Kıvrımlı boru bu ara parçaya geçiyor ve gerektiğinde sökülebiliyor. Borunun ucuna ekipman takılıyor, ekipman havanın hızını ve sıcaklığını ölçüyor. Birinci bağlayıcı boruyu ara parçaya sabitliyor. Boru üzerindeki birinci ayar bölgesi, borunun döndürülüp istenen açıda sabitlenmesini sağlıyor. Boru ile ekipman arasında silindirik bir adaptör var. Ekipman bağlayıcısı ekipmanı adaptöre bağlıyor. İkinci bağlayıcı ise adaptörü boruya bağlıyor. Adaptörün üzerindeki ikinci ayar bölgesi, ekipmanın yunuslama açısını ayarlamaya yarıyor. Adaptör, borudan çıkan yatak üzerinde dönüyor. Ekipman ağır olduğu için gövdeden boruya uzanan bir destek elemanı koyduk, borunun eğilmesini azaltıyor. Destek elemanı boruyu mekanik kelepçe ile kavrıyor. Ayar yaparken adaptöre geçici olarak bir lazer takıyoruz, ekipmanın konumunu onunla ölçüyoruz."
  }
];
