# nn from scratch

Bu yazıda bir neural network’ü gerçekten anlamak amacıyla, TensorFlow veya PyTorch gibi üst düzey kütüphaneler kullanmadan, yalnızca NumPy ile sıfırdan kodlamaya çalışıyorum.

“Zaten bu kadar güçlü araçlar varken neden tekerleği yeniden icat edelim?” sorusu benim de aklımdan geçti. Hatta uzun süre o şekilde ilerledim. Model çalışıyordu, sonuç alıyordum. Fakat bir noktada şunu fark ettim: Çalıştığını görüyorum ama neden çalıştığını matematiksel olarak tam açıklayamıyorum.

Bu yüzden bir adım geri atıp, işi en temel seviyesinden kurmaya karar verdim.

### Veri Seti ve Temel Mantık

Bu çalışmada klasik olarak MNIST veri setini kullanıyorum. MNIST, 28x28 piksel boyutunda, gri tonlamalı (0–255 arası değerler) el yazısı rakam görüntülerinden oluşur. Her bir görsel, temsil ettiği rakamla birlikte gelir; bu değere *label* diyoruz.

Bir görseli 28×28’lik bir matris olarak düşünebiliriz. Fakat modeli beslemek için bu matrisi düzleştirerek 784 elemanlı bir vektöre çeviriyoruz. Dolayısıyla problem şu hale geliyor: 784 boyutlu bir giriş vektörünü, 10 olası sınıftan birine eşlemek.

Eğer 784 girdiyi hiçbir ara katman olmadan doğrudan 10 çıkışa bağlarsak, elde ettiğimiz yapı özünde doğrusal bir modelden ibaret olur. Ancak el yazısı, **basit bir ağırlık toplamıyla (linear regression) ifade edilemeyecek kıvrımlar ve kapalı döngüler içerir.** Modelin bu **karmaşık görsel detayları** çözümleyebilmesi için, ona derinlik kazandıracak bir **gizli katman (hidden layer)** eklemek gerekiyor.

### Model Mimarisi

Kurguladığım modele input layerdan (yani görselin kendisi) sonra 10 değer içeren bir **hidden layer** ekliyorum. Bu hidden layer da output layera bağlı olacak. Output layerı da **One-Hot Encoding** ile 10 rakamdan oluşan bir vektöre çeviriyoruz.

![Model architecture](images/model-architecture.png)

$w^1$(10,784) şeklinde bir matriks. w ve A’nın matriks-çarpımının b ile toplamının sonucu $z^1$ vektörünü verir. Bu vektör 10 uzunluğundadır.

$z^1$ vektörüne ReLu activation fonksiyonu uygulandığında aldığımız çıktıya $A^1$diyoruz.

Bu fonksiyon $z^1$’in her bir elementine tek tek uygulandığından $A^1$ vektörü de 10 uzunluğundadır.

$w^2$  ise (10,10) şeklinde bir matriks. Bu matriksin $A^1$ile matriks-çarpımlarının $b^2$  ile toplamı ise bize $z^2$  vektörünü verir. $z^2$  vektörüne Softmax fonksiyonu uygulandığında aldığımız çıktıya $A^2$  diyoruz. $A^2$  de 10 uzunluğunda.

![Softmax output](images/softmax-output.png)

Burada, Softmax fonksiyonuna kısaca değinmek istiyorum. Softmax'ın temel işlevi, bir girdi vektöründeki her bir elemanı alıp, bunları 0 ile 1 arasında değerlere sahip ve toplamı 1'e eşit olan bir **olasılık dağılımına** dönüştürmektir.

![Softmax probability distribution](images/softmax-probability-distribution.png)

Dolayısıyla oluşturduğumuz model, tahmin yaparken $A^2$ vektöründeki değerlerden 1’e en yakın olanın indexine göre bir rakam tahmin ediyor.

### Modeli Eğitmek ve Backpropagation

Peki modeli eğitirken yaptığımız şey nedir? Ne yaparak model daha iyi tahminler yapmaya başlar? ReLU ve Softmax fonksiyonlarımız her zaman aynı işlemi yapıyor. Input layer da görsellerden geliyor, dolayısıyla W ve B matrikslerini değiştirmemiz gerek. Bunu da modelin halihazırdaki tahminleriyle gerçek label değerlerini karşılaştırarak yapıyoruz.

**Backpropagation Matematiği:**

Modelin eğitimi sırasında amaç, tahmin ile gerçek değer arasındaki farkı ölçen loss fonksiyonunu minimize etmektir.

Bunun için her bir ağırlığın (W) ve bias’ın (b) bu hataya ne kadar katkı yaptığını bilmemiz gerekir. Backpropagation tam olarak bunu yapar: Çıkış katmanındaki hatayı alır ve zincir kuralını kullanarak bu hatanın önceki katmanlara nasıl yayıldığını hesaplar.

Başka bir deyişle, her parametreye “Sen bu hatanın ne kadarından sorumlusun?” sorusunu sorarız. Aldığımız cevap, o parametreyi hangi yönde ve ne kadar değiştirmemiz gerektiğini söyler.

Eğer bir ağırlık küçük bir değişim yaptığında loss büyük ölçüde değişiyorsa, o ağırlık kritik bir rol oynuyordur. Eğer değişim loss’u neredeyse etkilemiyorsa, o parametre o anda daha az önemlidir.

Gradient dediğimiz şey, tam olarak bu hassasiyeti ölçer.

![Backpropagation gradient](images/backpropagation-gradient.jpeg)

Bunun için loss fonksiyonunun $W^{2}$,$W^1$,$b^2$,$b^1$ e göre türevini alırız. 

 $dZ^2$ matrisi $10 \times m$ boyutundadır (burada m eğitim örneği sayısı) ve her bir eleman, o nöronun ne kadar hata yaptığını gösterir.

![Loss gradient dZ2](images/loss-gradient-dz2.png)

Burada L için bir eşitlik belirlememiştik. Şimdilik L’yi tahmin ile label arasındaki fark olarak düşünebiliriz.

![Loss function](images/loss-function.png)

Gradient Descend:

![Gradient descent](images/gradient-descent.png)

```python
m, n = training_dataset.shape

val_data = training_dataset[0:1000]
train_data = training_dataset[1000:m]

X_val = val_data[:, 1:].T / 255.0
Y_val = val_data[:, 0].astype(int)

X_train = train_data[:, 1:].T / 255.0
Y_train = train_data[:, 0].astype(int)
```

Not: Piksel değerleri 0–255 aralığında olduğu için doğrudan kullanıldığında ağın içindeki hesaplanan değerler gereğinden büyük olabilir. Bu da öğrenme sırasında adımların dengesizleşmesine neden olur. 255’e bölerek veriyi 0–1 aralığına çekmek, daha kontrollü bir öğrenme süreci sağlar.

![Data preprocessing](images/data-preprocessing.png)

### LINKLER:

**Kaggle Notebook :** [https://www.kaggle.com/code/elifsyigit/neural-network-from-scratch](https://www.kaggle.com/code/elifsyigit/neural-network-from-scratch)

**GitHub :** [https://github.com/elifsyigit/mnist-nn-numpy](https://github.com/elifsyigit/mnist-nn-numpy)