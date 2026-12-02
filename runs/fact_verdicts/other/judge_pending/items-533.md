Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 4 items.

=== ITEM id=7cb48a6a6a9c186a ===
Gold sentences and facts:
Sentence 0: From September 1947 , Toyota 's small - sized vehicles were sold under the name `` Toyopet '' ( トヨペット ) . The first vehicle sold under this name was the Toyopet SA , but it also included vehicles such as the Toyopet SB light truck , Toyopet Stout light truck , Toyopet Crown , Toyopet Master , and the Toyopet Corona . The word `` Toyopet ( Japanese article ) '' was a nickname given to the Toyota SA due to its small size , as the result of a naming contest the Toyota Company organized in 1947 . However , when Toyota eventually entered the American market in 1957 with the Crown , the name was not well received due to connotations of toys and pets . The name was soon dropped for the American market , but continued in other markets until the mid-1960s .
  Fact 0.0: From September 1947, Toyota's small-sized vehicles were sold under the name 'Toyopet' (トヨペット).
  Fact 0.1: The first vehicle sold under the name Toyopet was the Toyopet SA.
  Fact 0.2: Toyopet vehicles also included the Toyopet SB light truck.
  Fact 0.3: Toyopet vehicles also included the Toyopet Stout light truck.
  Fact 0.4: Toyopet vehicles also included the Toyopet Crown.
  Fact 0.5: Toyopet vehicles also included the Toyopet Master.
  Fact 0.6: Toyopet vehicles also included the Toyopet Corona.
  Fact 0.7: The word 'Toyopet' was a nickname given to the Toyota SA due to its small size.
  Fact 0.8: The Toyopet nickname resulted from a naming contest the Toyota Company organized in 1947.
  Fact 0.9: When Toyota entered the American market in 1957 with the Crown, the Toyopet name was not well received due to connotations of toys and pets.
  Fact 0.10: The Toyopet name was soon dropped for the American market.
  Fact 0.11: The Toyopet name continued in other markets until the mid-1960s.

Retrieved items:
<item 1>
Toyota
Toyota - wikipedia Toyota Jump to : navigation , search For other uses , see Toyota ( disambiguation ) . Toyota Motor Corporation hkl headquarters in Toyota
City , Japan Type Public ( K.K. ) Traded as TYO : 7203 LSE : TYT NYSE : TM TOPIX Core 30 Component Industry Automotive Founded August 28 , 1937 ; 80 years ago (
1937 - 08 - 28 ) Headquarters Toyota , Aichi , Japan Area served Worldwide Key people Kiichiro Toyoda ( Chairman ) Shigeru Hayakawa ( Vice Chairman ) Takeshi
Uchiyamada ( President ) Products Automobiles , luxury vehicles , commercial vehicles , engines Production output 16,985,870 units ( CY 2015 ) Services Banking
, financing , leasing Revenue ¥ 28.40 trillion ( 2016 ) Operating income ¥ 2.85 trillion ( 2016 ) Profit ¥ 2.31 trillion ( 2016 ) Total assets ¥ 47.42 trillion
( 2016 ) Total equity ¥ 17.22 trillion ( 2016 ) Owner Toyota Industries ( 6.73 % ) Nippon Life ( 3.
</item 1>

<item 2>
Toyota
The company was number one in global automobile sales for the first quarter of 2008 . In 2007 , Toyota released an update of its full - sized truck , the Tundra
, produced in two American factories , one in Texas and one in Indiana . Motor Trend named the Tundra `` Truck of the Year '' , and the 2007 Toyota Camry `` Car
of the Year '' for 2007 . It also began the construction of two new factories , one to build the RAV4 in Woodstock , Ontario , Canada , and the other to build
the Toyota Prius in Blue Springs , Mississippi , USA . This plant was originally intended to build the Toyota Highlander , but Toyota decided to use the plant
in Princeton , Indiana , USA , instead . The company has also found recent success with its smaller models -- the Corolla and Yaris . 2010s ( edit ) In 2011 ,
Toyota , along with large parts of the Japanese automotive industry , suffered from a series of natural disasters . The 2011 Tōhoku earthquake and tsunami led
to a severe disruption of the supplier base and a drop in production and exports .
</item 2>

<item 3>
Toyota
Toyota Technical Center , Ann Arbor Charter Township , Michigan Toyota has a large presence in the United States with six major assembly plants in Huntsville ,
Alabama , Georgetown , Kentucky , Princeton , Indiana , San Antonio , Texas , Buffalo , West Virginia , and Blue Springs , Mississippi . Toyota had a joint -
venture operation with General Motors at New United Motor Manufacturing Inc. in Fremont , California , which began in 1984 and ended in 2009 . It still has a
joint venture with Subaru at Subaru of Indiana Automotive , Inc. in Lafayette , Indiana , which started in 2006 . In these assembly plants , the Camry and the
Tundra are manufactured , among others . Toyota marketing , sales , and distribution in the US are conducted through a separate subsidiary , Toyota Motor Sales
, U.S.A. , Inc . It has started producing larger trucks , such as the new Tundra , to go after the large truck market in the United States . Toyota is also
pushing hybrid vehicles in the US such as the Prius , Camry Hybrid , Highlander Hybrid , and various Lexus products . Currently , Toyota has no plans to offer
diesel motor options in its North American products , including the light - duty pickup trucks .
</item 3>

<item 4>
More than 7 million U.S. vehicles may be affected by a recall involving Takata airbags manufactured after 2000 for North America; Toyota offers free repairs
worldwide, and other North American automakers were also affected. Toyota entered the passenger-car market in 1936 with the Model AA and chose a new logo from
27,000 entries, changing its name from Toyoda to Toyota. The eight-stroke Japanese spelling was associated with good fortune. Its original logo remains a
corporate emblem in
</item 4>

<item 5>
In early 2007, Toyota and Daihatsu sold 2.348 million vehicles; Toyota sales rose 9.2%, driven by Corolla and Camry demand. Toyota held over 16% of the U.S.
market and ranked second by volume. It opened a San Antonio facility in 2006 but faced quality and recall-practice criticism. The 2008 crisis led to its first
projected annual loss in 70 years and an 11-day Japanese plant shutdown. The Century
</item 5>

<item 6>
Toyota began as an automobile division of Toyoda Automatic Loom Works in 1933, led by founder Kiichiro Toyoda. It developed the Type A engine in 1934 and its
first vehicles, the A1 and G1, in 1935; the Model AA passenger car followed in 1936. Toyota Motor Corporation became independent in 1937. Loom-patent sales to
Platt Brothers helped fund automobile development, while the jidoka principle later shaped Toyota’s production
</item 6>

<item 7>
The excerpts are fragmented references on Toyota’s history, including its first 40 years in Australia and first 50 years, Toyota archives, the 48HP truck
brochure, and a book on Lexus. They also cite Toyota’s U.S. anniversary, a 2009 report on Ford vans and the “chicken tax,” 1984 Japanese front-wheel-drive
production figures, UFJ Holdings, and Forbes’ Global 2000.
</item 7>

<item 8>
Toyota is a Japanese multinational manufacturer founded in 1937, known for cars and hybrids and also involved in electric vehicles, marine engines, military
vehicles, defense, and robotics. The text lists Toyota racing cars, including the TS010, TS020, and TS030–TS050 hybrids, alongside Japanese automakers, parts
suppliers, tuning firms, and bus manufacturers. It also places Toyota among Japan’s major Nikkei 225 and TOPIX companies.
</item 8>

<item 9>
Toyota’s sales price was 3,350 yen—400 yen below Ford and GM cars. In 1936, a logo contest drew 27,000 entries; the winner used “Toyoda” in katakana, but
Rizaburo Toyoda chose “Toyota” for its simpler appearance, eight lucky brush strokes, clearer sound, and distance from the image of rice farming. In
simplified-Chinese-speaking regions, Toyota is written 丰田. Japan’s separate dealership channels
</item 9>

<item 10>
Toyota
Inside Investor . Retrieved July 24 , 2013 . Jump up ^ `` The Story of Sakichi Toyoda '' . Toyota Industries Corporation . Retrieved September 22 , 2017 . Jump
up ^ `` History Of Toyota '' . Toyota . Retrieved August 15 , 2011 . Jump up ^ `` Toyota Company History from 1867 to 1939 '' . Toyota . Archived from the
original on May 10 , 2013 . Retrieved September 11 , 2010 . Jump up ^ `` Information from a sign at the Toyota Museum in Nagakute - cho , Aichi - gun , Aichi
Pref '' . Toyota . Archived from the original on November 20 , 2012 . Retrieved December 7 , 2012 . Jump up ^ Schmitt , Bertel ( July 5 , 2011 ) . `` At Home
With The Toyodas -- And A Mysterious Cherry Tree '' . Thetruthaboutcars . Retrieved August 15 , 2011 . Jump up ^ Davis , Pedr ( 1999 ) .
</item 10>

<item 11>
Toyota
However , when Toyota eventually entered the American market in 1957 with the Crown , the name was not well received due to connotations of toys and pets . The
name was soon dropped for the American market , but continued in other markets until the mid-1960s . 1960s -- 1970s ( edit ) By the early 1960s , the US had
begun placing stiff import tariffs on certain vehicles . The so - called `` chicken tax '' of 1964 placed a 25 % tax on imported light trucks . In response to
the tariff , Toyota , Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s . 1980s ( edit ) With over 40 million sold , the
Corolla is one of the most popular and best selling cars in the world . Toyota received its first Japanese Quality Control Award at the start of the 1980s and
began participating in a wide variety of motorsports . Due to the 1973 oil crisis , consumers in the lucrative US market began turning to small cars with better
fuel economy .
</item 11>

<item 12>
Toyota
1990s ( edit ) In the 1990s , Toyota began to branch out from producing mostly compact cars by adding many larger and more luxurious vehicles to its lineup ,
including a full - sized pickup , the T100 ( and later the Tundra ) , several lines of SUVs , a sport version of the Camry , known as the Camry Solara , and the
Scion brand . They would also launch newer and arguably more iconic iterations of their sports cars , namely the MR2 , Celica , and Supra during this era , all
of which have already become icons of the 1990s . With a major presence in Europe , due to the success of Toyota Team Europe , the corporation decided to set up
Toyota Motor Europe Marketing and Engineering , TMME , to help market vehicles in the continent . Two years later , Toyota set up a base in the United Kingdom ,
TMUK , as the company 's cars had become very popular among British drivers . Bases in Indiana , Virginia , and Tianjin were also set up . In 1999 , the company
decided to list itself on the New York and London Stock Exchanges .
</item 12>

<item 13>
Toyota
Akio Toyoda became the new president and CEO of the company on June 23 , 2009 , by replacing Katsuaki Watanabe , who became the new vice chairman by replacing
Katsuhiro Nakagawa . Worldwide presence ( edit ) The Toyota Camry is assembled in several facilities around the world including Australia , China , Taiwan ,
Japan , Malaysia , the Philippines , Pakistan , Russia , Thailand , India , Vietnam , and the United States Toyota has factories in most parts of the world ,
manufacturing or assembling vehicles for local markets in Japan , Australia , India , Sri Lanka , Canada , Indonesia , Poland , South Africa , Turkey , Colombia
, the United Kingdom , the United States , France , Brazil , Portugal , and more recently , Argentina , Czech Republic , Mexico , Malaysia , Thailand , Pakistan
, Egypt , China , Vietnam , Venezuela , the Philippines , and Russia .
</item 13>

<item 14>
Toyota Motor Company was registered in 1937. Its postwar “Toyopet” name covered models including the Crown and Corona, but was dropped in the U.S. because it
suggested toys and pets. After the 1973 oil crisis boosted demand for fuel-efficient cars, Toyota grew the Corolla’s global success, won a Japanese quality
award, and entered motorsports. It merged with Toyota Motor Sales in 1982, partnered with GM at NUMMI, and launched Lexus in 198
</item 14>

<item 15>
Toyota, headquartered in Toyota City, Japan, also has offices in Tokyo and Nagoya and operates a nearby technical center and manufacturing plant. Akio Toyoda
became president and CEO in 2009. Beyond automobiles, Toyota provides financial services and builds robots. Its global manufacturing and assembly network spans
Japan and numerous countries across Asia, Europe, Africa, and the Americas, serving local markets worldwide. The text also lists activities including
motorsports, aerospace, philanthropy, education, robotics, agriculture, sewing technology
</item 15>

<item 16>
Toyota
In Chinese - speaking countries using simplified Chinese characters ( e.g. China ) , Toyota is known as `` 丰田 '' ( pronounced as Fēngtián in Mandarin Chinese
and Hɔng Tshan in Minnanese ) . These are the same characters as the founding family 's name `` Toyoda '' in Japanese . Logo until 1989 , now still used as a
corporate logo Logo since 1989 Japan ( edit ) Toyota Store Aichi Toyopet Store , Saitama Corolla Store Kyotanabe Netz Store , Tsurumi - ku , Osaka Wikimedia
Commons has media related to Toyota dealerships . In Japan , Toyota currently maintains separate dealership sales channels . The first sales channel established
in 1946 called `` Toyota Store '' ( トヨタ 店 Toyota Mise ) sells large luxury sedans such as the Toyota Century , and the Toyota Crown . In 1955 , the `` Toyopet
Store '' ( トヨペット 店 Toyopetto - ten ) arrived , originally established to sell the Toyota Corona and the Toyopet ToyoAce truck .
</item 16>

<item 17>
Toyota, founded in 1937 from Toyoda loom works, grew into a global automaker with hundreds of subsidiaries, extensive model and dealership networks, and brands
including Lexus. Its Toyota Production System emphasizes just-in-time manufacturing, quality, teamwork, and continuous improvement. By 2017, Toyota and Lexus
had sold 10 million hybrids; the Prius family exceeded six million, with major fuel and CO₂ savings. The company also operates in finance, robotics, motorsport,
marine and other
</item 17>

<item 18>
Toyota
American car manufacturers had considered small economy cars to be an entry - level product , and their small vehicles employed a low level of quality to keep
the price low . Conservative Toyota held on to rear - wheel - drive designs for longer than most ; while a clear first in overall production they were only
third in production of front - wheel - drive cars in 1983 , behind Nissan and Honda . In part due to this , Nissan 's Sunny managed to squeeze by the Corolla in
numbers built that year . In 1982 , the Toyota Motor Company and Toyota Motor Sales merged into one company , the Toyota Motor Corporation . Two years later ,
Toyota entered into a joint venture with General Motors called the New United Motor Manufacturing , Inc , NUMMI , operating an automobile - manufacturing plant
in Fremont , California . The factory was an old General Motors plant that had been closed for two years . Toyota then started to establish new brands at the
end of the 1980s , with the launch of their luxury division Lexus in 1989 .
</item 18>

<item 19>
Toyota
The sales price was 3,350 yen , 400 yen cheaper than Ford or GM cars . House of Toyota founder Kiichiro Toyoda , near Toyota City In September 1936 , the
company ran a public competition to design a new logo . Of 27,000 entries , the winning entry was the three Japanese katakana letters for `` Toyoda '' in a
circle . But Rizaburo Toyoda , who had married into the family and was not born with that name , preferred `` Toyota '' ( トヨタ ) because it took eight brush
strokes ( a lucky number ) to write in Japanese , was visually simpler ( leaving off the diacritic at the end ) , and with a voiceless consonant instead of a
voiced one ( voiced consonants are considered to have a `` murky '' or `` muddy '' sound compared to voiceless consonants , which are `` clear '' ) . Inside the
house of Toyota founder Kiichiro Toyoda , near Toyota City Since toyoda literally means `` fertile rice paddies '' , changing the name also prevented the
company from being associated with old - fashioned farming .
</item 19>

<item 20>
Toyota
The principle of jidoka , which means the machine stops itself when a problem occurs , became later a part of the Toyota Production System . Looms were built on
a small production line . In 1929 , the patent for the automatic loom was sold to the British company Platt Brothers , generating the starting capital for the
automobile development . Mass production of Toyoda automated loom , displayed at the Toyota Museum in Nagakute - cho , Aichi - gun , Aichi Pref . Japan The
production of Toyota automobiles was started in 1933 as a division of Toyoda Automatic Loom Works devoted to the production of automobiles under the direction
of the founder 's son , Kiichiro Toyoda . Its first vehicles were the A1 passenger car and the G1 in 1935 . The Toyota Motor Co. was established as an
independent company in 1937 Toyoda Standard Sedan AA 1936 Vehicles were originally sold under the name `` Toyoda '' ( トヨダ ) , from the family name of the
company 's founder , Kiichirō Toyoda . In April 1936 , Toyoda 's first passenger car , the Model AA , was completed .
</item 20>
=== END ITEM id=7cb48a6a6a9c186a ===

=== ITEM id=fe9d7c5eb921197f ===
Gold sentences and facts:
Sentence 0: For thousands of years , seawater pearls were retrieved by divers in the Indian Ocean in areas such as the Persian Gulf , the Red Sea and the Gulf of Mannar . Evidence also suggest a prehistoric origin to pearl diving in these regions . Starting in the Han Dynasty ( 206 BC -- 220 AD ) , the Chinese hunted extensively for seawater pearls in the South China Sea . In the 14th - century Arabian Sea , the traveller Ibn Battuta provided the earliest known description of pearl diving by means of attaching a cord to the diver 's waist .
  Fact 0.0: For thousands of years, seawater pearls were retrieved by divers in the Indian Ocean.
  Fact 0.1: Seawater pearls were retrieved by divers in the Persian Gulf.
  Fact 0.2: Seawater pearls were retrieved by divers in the Red Sea.
  Fact 0.3: Seawater pearls were retrieved by divers in the Gulf of Mannar.
  Fact 0.4: Evidence suggests a prehistoric origin to pearl diving in the Persian Gulf, the Red Sea and the Gulf of Mannar.
  Fact 0.5: Starting in the Han Dynasty (206 BC to 220 AD), the Chinese hunted extensively for seawater pearls in the South China Sea.
  Fact 0.6: In the 14th-century Arabian Sea, the traveller Ibn Battuta provided the earliest known description of pearl diving.
  Fact 0.7: Ibn Battuta's description of pearl diving involved attaching a cord to the diver's waist.

Retrieved items:
<item 1>
Pearl
1 British Isles 7.2 Pearl farming 8 Timeline of pearl production 9 Freshwater pearl farming 10 Momme weight 11 In jewelry 11.1 Gallery 11.2 Shapes 11.3 Lengths
of pearl necklaces 11.4 Colors 12 Religious references 12.1 Hindu scriptures 12.2 Hebrew scriptures 12.3 New Testament scriptures 12.4 Islamic scriptures 12.5
Additional references 13 See also 14 References 15 External links Etymology ( edit ) The English word pearl comes from the French perle , originally from the
Latin perna meaning leg , after the ham - or mutton leg - shaped bivalve . Definition ( edit ) A black pearl and a shell of the black - lipped pearl oyster .
The iridescent colors originate from nacre layers . All shelled mollusks can , by natural processes , produce some kind of `` pearl '' when an irritating
microscopic object becomes trapped within its mantle folds , but the great majority of these `` pearls '' are not valued as gemstones .
</item 1>

<item 2>
Pearl
August 13 , 2013 . Archived from the original on February 21 , 2014 . Jump up ^ Kunz , George F. ; Stevenson , Charles ( 1908 ) . The book of the pearl . New
York : The Century Co. p. 412 . Archived from the original on May 14 , 2016 . Jump up ^ Kunz , George F. ; Stevenson , Charles ( 1908 ) . The book of the pearl
. New York : The Century Co. p. 350 . Archived from the original on May 14 , 2016 . External links ( edit ) Wikimedia Commons has media related to : Pearl (
category ) Wikisource has the text of the 1921 Collier 's Encyclopedia article Pearl . The History of Pearls . PBS Pearl History Special . Recover the major
pearl produce country by aquaculture in UAE ( Japanese page with English narration ) Jewellery Forms Anklet Barrette Belt buckle Belly chain Bindi Bolo tie
Bracelet Brooch Chatelaine Collar pin Crown Cufflink Earring Ferronnière Lapel pin Necklace Pectoral Pendant Ring Tiara Tie
</item 2>

<item 3>
Pearl
It is a naturally occurring , non-nacreous , calcareous concretion ( pearl ) from a giant clam . Because it did not grow in a pearl oyster it is not pearly ;
instead the surface is glossy like porcelain . Other pearls from giant clams are known to exist , but this is a particularly large one weighing 14 lb ( 6.4 kg )
. The largest known pearl ( also from a giant clam ) was found in the Philippines as well by a fisherman from Puerto Princesa , Palawan Island . The enormous
pearl is 30 cm wide ( 1 ft ) , 67 cm long ( 2.2 ft ) and weighs 75 lb ( 34 kg ) . History ( edit ) Pearl hunting ( edit ) Main article : Pearl hunting A 14th -
century piece of clothing used by Kuwaiti divers searching for pearls in the Persian Gulf The ancient chronicle Mahavamsa mentions of the thriving pearl
industry in the port of Oruwella in the Gulf of Mannar in Sri Lanka .
</item 3>

<item 4>
Pearl
Australia also has one of the world 's last remaining fleets of pearl diving ships . Australian pearl divers dive for south sea pearl oysters to be used in the
cultured south sea pearl industry . The catch of pearl oysters is similar to the numbers of oysters taken during the natural pearl days . Hence significant
numbers of natural pearls are still found in the Australian Indian Ocean waters from wild oysters . X-ray examination is required to positively verify natural
pearls found today . Types of cultured pearls ( edit ) A blister pearl , a half - sphere , formed flush against the shell of the pearl oyster . Keshi pearls ,
although they often occur by chance , are not considered natural . They are a byproduct of the culturing process , and hence do not happen without human
intervention . They are quite small , typically only a few millimeters . Keshi pearls are produced by many different types of marine mollusks and freshwater
mussels in China . Keshi pearls are actually a mistake in the cultured pearl seeding process . In seeding the cultured pearl , a piece of mantle muscle from a
sacrificed oyster is placed with a bead of mother of pearl within the oyster .
</item 4>

<item 5>
Pearl
Prized for their exquisitely beautiful ' orient ' or lustre , South Sea pearls are now farmed in various parts of the world where the Pinctada maxima oysters
can be found , with the finest South Sea pearls being produced by Paspaley along the remote coastline of North - Western Australia . White and silver colored
South Sea pearls tend to come from the Broome area of Australia , while golden colored ones are more prevalent in the Philippines and Indonesia . A farm in the
Gulf of California , Mexico , is culturing pearls from the black lipped Pinctada mazatlanica oysters and the rainbow lipped Pteria sterna oysters . Also called
Concha Nácar , the pearls from these rainbow lipped oysters fluoresce red under ultraviolet light . From other species ( edit ) A shell of the Indian volute ,
Melo melo , surrounded by a number of pearls from this species Conch pearl pendant Biologically speaking , under the right set of circumstances , almost any
shelled mollusk can produce some kind of pearl . However , most of these molluskan pearls have no luster or iridescence .
</item 5>

<item 6>
Pearl
Jump up ^ Senaveratna , John M ( 1930 ) . The story of the Sinhalese : From the most ancient times up to the end of `` The Mahavasna '' , or great dynasty ;
Vijaya to Maha Sena ( B.C. 543 to A.D. 302 ) . W.M.A. Wahid . pp. 16 -- 9 , 46,130,144 -- 8,161 -- 3,213 . ASIN B000874SS0 . ISBN 9788120612716 . Archived from
the original on December 20 , 2017 . Jump up ^ Kunz , George F. ; Stevenson , Charles ( 1908 ) . The book of the pearl . New York : The Century Co. p. 2 .
Archived from the original on May 14 , 2016 . Jump up ^ R. Raghu Prasad and P.V. Ramachandran Nair ( 1973 ) . `` India and the Indian Ocean Fisheries '' ( PDF )
. Journal of the Marine Biological Association of India .
</item 6>

<item 7>
Pearl
It also records that eight varieties of pearls accompanied Prince Vijaya 's embassy to the Pandyan king as well as king Devanampiya Tissa 's embassy to Emperor
Ashoka . Pliny the Elder ( 23 -- 79AD ) praised the pearl fishery of the Gulf as most productive in the world . For thousands of years , seawater pearls were
retrieved by divers in the Indian Ocean in areas such as the Persian Gulf , the Red Sea and the Gulf of Mannar . Evidence also suggest a prehistoric origin to
pearl diving in these regions . Starting in the Han Dynasty ( 206 BC -- 220 AD ) , the Chinese hunted extensively for seawater pearls in the South China Sea .
In the 14th - century Arabian Sea , the traveller Ibn Battuta provided the earliest known description of pearl diving by means of attaching a cord to the diver
's waist . Catching of pearls , Bern Physiologus ( 9th century ) When Spanish conquistadors arrived in the Western Hemisphere , they discovered that around the
islands of Cubagua and Margarita , some 200 km north of the Venezuelan coast , was an extensive pearl bed ( a bed of pearl oysters ) .
</item 7>

<item 8>
Pearl
Pearls of abalone , or pāua , are mabe pearls , or blister pearls , unique to New Zealand waters and are commonly referred to as ' blue pearls ' . They are
admired for their incredible luster and naturally bright vibrant colors that are often compared to opal . Another example is the conch pearl ( sometimes
referred to simply as the ' pink pearl ' ) , which is found very rarely growing between the mantle and the shell of the queen conch or pink conch , Strombus
gigas , a large sea snail or marine gastropod from the Caribbean Sea . These pearls , which are often pink in color , are a by - product of the conch fishing
industry , and the best of them display a shimmering optical effect related to chatoyance known as ' flame structure ' . Somewhat similar gastropod pearls ,
this time more orange in hue , are ( again very rarely ) found in the horse conch Pleuroploca gigantea . The second largest pearl known was found in the
Philippines in 1934 and is known as the Pearl of Lao Tzu .
</item 8>

<item 9>
Pearl
Journal of the Marine Biological Association of India . 15 : 1 -- 19 . Archived ( PDF ) from the original on July 18 , 2011 . Jump up ^ Arnold Wright ( 1999 ) .
Twentieth century impressions of Ceylon : its history , people , commerce , industries , and resources . p. 227 . ISBN 81 - 206 - 1335 - X . Archived from the
original on January 18 , 2017 . Jump up ^ James Hornell ( 2009 ) . The Indian Pearl Fisheries of the Gulf of Manar and Palk Bay . BiblioBazaar . p. 6 . ISBN 1 -
110 - 87096 - 5 . Archived from the original on January 18 , 2017 . Jump up ^ De Silva , K.M. ( 1995 ) . Volume 2 of History of Ceylon , History of Ceylon :
History of Sri Lanka . Peradeniya : Ceylon University Press . p. 56 . ISBN 955 - 589 - 004 - 8 .
</item 9>

<item 10>
Pearl
While white , and more recently black , saltwater pearls are by far the most popular , other color tints can be found on pearls from the oceans . Pink , blue ,
champagne , green , black and even purple saltwater pearls can be encountered , but to collect enough of these rare colors to form a complete string of the same
size and same shade can take years . Religious references ( edit ) This section needs additional citations for verification . Please help improve this article
by adding citations to reliable sources . Unsourced material may be challenged and removed . ( March 2018 ) ( Learn how and when to remove this template message
) Hindu scriptures ( edit ) The Hindu tradition describes the sacred Nine Pearls which were first documented in the Garuda Purana , one of the books of the
Hindu mythology . Ayurveda contains references to pearl powder as a stimulant of digestion and to treat mental ailments . According to Marco Polo , the kings of
Malabar wore a necklace of 104 rubies and pearls which was given from one generation of kings to the next . The reason was that every king had to say 104
prayers every morning and every evening .
</item 10>
=== END ITEM id=fe9d7c5eb921197f ===

=== ITEM id=990aa0607575afc4 ===
Gold sentences and facts:
Sentence 0: The Cathedral Church of the Holy Spirit, Guildford is the Anglican cathedral at Guildford, Surrey, England.
  Fact 0.0: The Cathedral Church of the Holy Spirit, Guildford is an Anglican cathedral.
  Fact 0.1: The Cathedral Church of the Holy Spirit, Guildford is located at Guildford, Surrey, England.
Sentence 1: St Paul's Cathedral, London, is an Anglican cathedral, the seat of the Bishop of London and the mother church of the Diocese of London.
  Fact 1.0: St Paul's Cathedral, London is an Anglican cathedral.
  Fact 1.1: St Paul's Cathedral, London is the seat of the Bishop of London.
  Fact 1.2: St Paul's Cathedral, London is the mother church of the Diocese of London.

Retrieved items:
<item 1>
Diocese of Guildford
The Diocese of Guildford is a Church of England diocese covering nine of the eleven districts in Surrey, much of north-east Hampshire and a parish in Greater
London.

 The cathedral is Guildford Cathedral and the bishop is the Bishop of Guildford.

 Of the two provinces of the church it falls within the Province of Canterbury.
</item 1>

<item 2>
Diocese of Salisbury
The Diocese of Salisbury is a Church of England diocese in the south of England, within the ecclesiastical Province of Canterbury.

 The diocese covers most of Dorset (excepting the deaneries of Bournemouth and Christchurch, which fall within the Diocese of Winchester), and most of Wiltshire
(excepting a part in the north and Swindon).

 The diocese is led by the Bishop of Salisbury (Nick Holtam) and the diocesan synod.

 The bishop's seat is at Salisbury Cathedral.
</item 2>

<item 3>
Lanesborough School
Lanesborough School is an independent, preparatory school in Guildford, Surrey.

 The school was established in 1930 and acts as the choir school for Guildford Cathedral.

 Lanesborough is an important feeder school for RGS Guildford.
</item 3>

<item 4>
Lincoln Cathedral
Lincoln Cathedral or the Cathedral Church of the Blessed Virgin Mary of Lincoln, and sometimes St. Mary's Cathedral in Lincoln, England is the seat of the
Anglican bishop.

 Building commenced in 1088 and continued in several phases throughout the medieval period.

 It was the tallest building in the world for 238 years (1311–1549), and the first building to hold that title after the Great Pyramid of Giza.

 The central spire collapsed in 1549 and was not rebuilt.

 The cathedral is the third largest in Britain (in floor area) after St Paul's and York Minster, being 484 by .

 It is highly regarded by architectural scholars; the eminent Victorian writer John Ruskin declared: "I have always held... that the cathedral of Lincoln is out
and out the most precious piece of architecture in the British Isles and roughly speaking worth any two other cathedrals we have."
</item 4>

<item 5>
Dean of Guildford
The Dean of Guildford is the head ("primus inter pares" – first among equals) and chair of the chapter of canons, the ruling body of Guildford Cathedral.

 The dean and chapter are based at the "Cathedral Church of the Holy Spirit" in Guildford.

 The cathedral is the mother church of the Diocese of Guildford and seat of the Bishop of Guildford.

 The current dean is Dianna Gwilliams, who was installed on 15 September 2013.
</item 5>

<item 6>
Barry Rose
Barry Michael Rose OBE, FRAM, FRSCM, Hon.D.Mus, Hon.FGCM, Hon FRCO, M.Univ., (Surrey), born 24 May 1934) is a choir trainer and organist.

 He is best known for founding the choir and the pattern of daily sung Worship at the new Guildford Cathedral in 1961, and later, on 29 July 1981, directing the
music at the wedding of Charles, Prince of Wales and Diana, Princess of Wales formerly Lady Diana Frances Spencer, at St Paul's Cathedral in London.
</item 6>

<item 7>
Minster (church)
Minster is an honorific title given to particular churches in England, most famously York Minster in York, Westminster in London and Southwell Minster in
Southwell.

 The term "minster" is first found in royal foundation charters of the 7th century.

 Although it corresponds to the Latin "monasterium" or monastery, it then designated any settlement of clergy living a communal life and endowed by charter with
the obligation of maintaining the daily office of prayer.

 Widespread in 10th-century Anglo-Saxon England, minsters declined in importance with the systematic introduction of parishes and parish churches from the 11th
century onwards.

 It continued as a title of dignity in later medieval England, for instances where a cathedral, monastery, collegiate church or parish church had originated
with an Anglo-Saxon foundation.

 Eventually a minster came to refer more generally to "any large or important church, especially a collegiate or cathedral church".

 In the 21st century, the Church of England has designated additional minsters by bestowing the status on existing parish churches.
</item 7>

<item 8>
Exterior sculpture of Guildford Cathedral
The Exterior sculpture of Guildford Cathedral provides many artistic features, including sculptures, engravings and more by some of England’s finest sculptors
and craftsmen of the 1950s and 1960s.

 The people who worked on the cathedral include: Edward Maufe, Alan Collins, Vernon Hill, Eric Gill, John Hutton, Dennis Huntley and others.
</item 8>

<item 9>
Guildford Cathedral
The Cathedral Church of the Holy Spirit, Guildford is the Anglican cathedral at Guildford, Surrey, England.

 The Lord Onslow donated the land on which the Cathedral was built with a covenant for this purpose.

 Designed by Sir Edward Maufe and built between 1936 and 1961, it is the seat of the Diocese of Guildford.
</item 9>

<item 10>
St Paul's Cathedral
St Paul's Cathedral, London, is an Anglican cathedral, the seat of the Bishop of London and the mother church of the Diocese of London.

 It sits on Ludgate Hill at the highest point of the City of London and is a Grade 1 listed building.

 Its dedication to Paul the Apostle dates back to the original church on this site, founded in AD 604.

 The present cathedral, dating from the late 17th century, was designed in the English Baroque style by Sir Christopher Wren.

 Its construction, completed in Wren's lifetime, was part of a major rebuilding programme in the City after the Great Fire of London.
</item 10>

<item 11>
Chelmsford Cathedral
Chelmsford Cathedral in the city of Chelmsford, Essex, England, is dedicated to St Mary the Virgin, St Peter and St Cedd.

 It became a cathedral when the Anglican Diocese of Chelmsford was created in 1914 and is the seat of the Bishop of Chelmsford.
</item 11>

<item 12>
St Philip's Cathedral, Birmingham
The Cathedral Church of Saint Philip is the Church of England cathedral and the seat of the Bishop of Birmingham.

 Built as a parish church and consecrated in 1715, St Philip's became the cathedral of the newly formed Diocese of Birmingham in 1905.

 St Philip's was built in the early 18th century in the Baroque style by Thomas Archer and is located on Colmore Row, Birmingham, England.

 The cathedral is a Grade I listed building.

 St Philip's is the third smallest cathedral in England after Derby and Chelmsford.
</item 12>

<item 13>
Temple Bar, London
Temple Bar was the principal ceremonial entrance to the City of London on its western side from the City of Westminster.

 It is situated on the historic royal ceremonial route from the Tower of London to the Palace of Westminster, the two chief residences of the mediaeval English
monarchs, and from the Palace of Westminster to St Paul's Cathedral.

 The road east of Temple Bar and within the City is Fleet Street, the road to the west, in Westminster, is The Strand.

 At Temple Bar the Corporation of the City of London formerly erected a barrier to regulate trade into the City.

 The 19th century Royal Courts of Justice are located next to it on its north side, having been moved from Westminster Hall.

 To its south is the Temple Church and the Inner Temple and Middle Temple Inns of Court.

 As the most important entrance to the City of London from Westminster, it was formerly long the custom for the monarch to halt at Temple Bar before entering
the City of London, in order for the Lord Mayor to offer the Corporation's pearl-encrusted Sword of State as a token of loyalty.
</item 13>

<item 14>
Brentwood Cathedral
The Cathedral of St Mary and St Helen is the Roman Catholic cathedral in the English town of Brentwood, Essex.

 It is the seat of the Diocese of Brentwood.
</item 14>

<item 15>
York Minster
The Cathedral and Metropolitical Church of Saint Peter in York, commonly known as York Minster, is the cathedral of York, England, and is one of the largest of
its kind in Northern Europe.

 The minster is the seat of the Archbishop of York, the second-highest office of the Church of England, and is the mother church for the Diocese of York and the
Province of York.

 It is run by a dean and chapter, under the Dean of York.

 The title "minster" is attributed to churches established in the Anglo-Saxon period as missionary teaching churches, and serves now as an honorific title.

 Services in the minster are sometimes regarded as on the High Church or Anglo-Catholic end of the Anglican continuum.
</item 15>

<item 16>
St Paul's Anglican Cathedral Hall, Rockhampton
St Paul's Anglican Cathedral Hall is a heritage-listed church hall at 89 William Street, Rockhampton, Rockhampton Region, Queensland, Australia.

 It is adjacent to St Paul's Anglican Cathedral.

 It was designed by Louis Spier Robertson and built  1900 .

 It is also known as St Paul's Anglican Cathedral Offices, St Paul's Anglican Cathedral Parish Hall, and St Paul's Day School (1902-1912).

 It was added to the Queensland Heritage Register on 23 June 2000.
</item 16>

<item 17>
St Paul's Cathedral, Rockhampton
St Paul's Anglican Cathedral is a heritage-listed cathedral at 89 William Street, Rockhampton, Rockhampton Region, Queensland, Australia.

 It was designed principally by Annersley Voysey and built from 1883 to 1953.

 It is also known as St Paul's Church of England and St Paul's Church of England Cathedral.

 It was added to the Queensland Heritage Register on 21 October 1992.

 The associated hall and offices were listed on the Queensland Heritage Register on 23 June 2000.
</item 17>

<item 18>
St Mary de Lode Church, Gloucester
St Mary de Lode Church, Archdeacon Street, Gloucester GL1 2QT, is a Church of England church immediately outside the grounds of Gloucester Cathedral.

 It is believed by some to be on the site of the first Christian church in Britain.

 The church is in the Diocese of Gloucester and Grade I listed by English Heritage.

 It has also been known as "St. Mary Before the Gate of St. Peter", "St. Mary Broad Gate" and "St. Mary De Port".
</item 18>

<item 19>
St Chad's Cathedral, Birmingham
The Metropolitan Cathedral Church and Basilica of Saint Chad is the mother church of the Archdiocese of Birmingham and province of the Catholic Church in Great
Britain and is dedicated to Saint Chad of Mercia.

 Built by Augustus Welby Pugin and substantially complete by 1841, St Chad's is one of the first four Catholic churches that were constructed after the English
Reformation and raised to cathedral status in 1852.

 It is one of only four minor basilicas in England (the others being Downside Abbey, the National Shrine of Our Lady at Walsingham and Corpus Christi Priory,
this last now disused).

 St Chad's is a Grade II* listed building.

 The cathedral is located in a public greenspace near St Chad's Queensway, in central Birmingham.

 s of 2014 the Archbishop was Bernard Longley and the Dean Canon Gerry Breen.
</item 19>

<item 20>
Lichfield Cathedral
Lichfield Cathedral is situated in Lichfield, Staffordshire, England.

 It is the only medieval English cathedral with three spires.

 The Diocese of Lichfield covers all of Staffordshire, much of Shropshire and part of the Black Country and West Midlands.

 The 99th and current Bishop of Lichfield is Michael Ipgrave who was appointed on 10 June 2016.
</item 20>
=== END ITEM id=990aa0607575afc4 ===

=== ITEM id=b907f963bb7d318f ===
Gold sentences and facts:
Sentence 0: In the light - dependent reactions ( mainly three vital reaction steps : ( I ) Hill and Bendall 's Z - scheme of cyclic and non-cyclic reactions , ( II ) Mitchell 's chemi - osmosis for ATP synthesis and ( III ) Dolai 's S - state diagrams in water - splitting ) , one molecule of the pigment chlorophyll absorbs one photon and loses one electron . This electron is passed to a modified form of chlorophyll called pheophytin , which passes the electron to a quinone molecule , starting the flow of electrons down an electron transport chain that leads to the ultimate reduction of NADP to NADPH . In addition , this creates a proton gradient ( energy gradient ) across the chloroplast membrane , which is used by ATP synthase in the synthesis of ATP . The chlorophyll molecule ultimately regains the electron it lost when a water molecule is split in a process called photolysis , which releases a dioxygen ( O ) molecule as a waste product .
  Fact 0.0: The light-dependent reactions have three vital reaction steps.
  Fact 0.1: Step I of the light-dependent reactions is Hill and Bendall's Z-scheme of cyclic and non-cyclic reactions.
  Fact 0.2: Step II of the light-dependent reactions is Mitchell's chemi-osmosis for ATP synthesis.
  Fact 0.3: Step III of the light-dependent reactions is Dolai's S-state diagrams in water-splitting.
  Fact 0.4: In the light-dependent reactions, one molecule of the pigment chlorophyll absorbs one photon.
  Fact 0.5: In the light-dependent reactions, one molecule of chlorophyll loses one electron.
  Fact 0.6: The lost electron is passed to a modified form of chlorophyll called pheophytin.
  Fact 0.7: Pheophytin passes the electron to a quinone molecule.
  Fact 0.8: This starts the flow of electrons down an electron transport chain.
  Fact 0.9: The electron transport chain leads to the ultimate reduction of NADP to NADPH.
  Fact 0.10: The electron flow creates a proton gradient (energy gradient) across the chloroplast membrane.
  Fact 0.11: ATP synthase uses the proton gradient in the synthesis of ATP.
  Fact 0.12: The chlorophyll molecule ultimately regains the electron it lost.
  Fact 0.13: The electron is regained when a water molecule is split in a process called photolysis.
  Fact 0.14: Photolysis releases a dioxygen (O) molecule as a waste product.
Sentence 1: Although photosynthesis is performed differently by different species , the process always begins when energy from light is absorbed by proteins called reaction centres that contain green chlorophyll pigments . In plants , these proteins are held inside organelles called chloroplasts , which are most abundant in leaf cells , while in bacteria they are embedded in the plasma membrane . In these light - dependent reactions , some energy is used to strip electrons from suitable substances , such as water , producing oxygen gas . The hydrogen freed by the splitting of water is used in the creation of two further compounds that act as an immediate energy storage means : reduced nicotinamide adenine dinucleotide phosphate ( NADPH ) and adenosine triphosphate ( ATP ) , the `` energy currency '' of cells .
  Fact 1.0: Photosynthesis is performed differently by different species.
  Fact 1.1: Photosynthesis always begins when energy from light is absorbed by proteins called reaction centres.
  Fact 1.2: Reaction centres are proteins that contain green chlorophyll pigments.
  Fact 1.3: In plants, reaction centres are held inside organelles called chloroplasts.
  Fact 1.4: Chloroplasts are most abundant in leaf cells.
  Fact 1.5: In bacteria, reaction centres are embedded in the plasma membrane.
  Fact 1.6: In the light-dependent reactions, some energy is used to strip electrons from suitable substances, such as water.
  Fact 1.7: The light-dependent reactions produce oxygen gas.
  Fact 1.8: The hydrogen freed by splitting water is used in the creation of two further compounds.
  Fact 1.9: The two compounds act as an immediate energy storage means.
  Fact 1.10: The two compounds are reduced nicotinamide adenine dinucleotide phosphate (NADPH) and adenosine triphosphate (ATP).
  Fact 1.11: ATP is the energy currency of cells.
Sentence 2: Photosynthesis occurs in two stages . In the first stage , light - dependent reactions or light reactions capture the energy of light and use it to make the energy - storage molecules ATP and NADPH . During the second stage , the light - independent reactions use these products to capture and reduce carbon dioxide .
  Fact 2.0: Photosynthesis occurs in two stages.
  Fact 2.1: In the first stage, light-dependent reactions (light reactions) capture the energy of light.
  Fact 2.2: In the first stage, the light-dependent reactions use the captured energy to make the energy-storage molecules ATP and NADPH.
  Fact 2.3: During the second stage, the light-independent reactions use ATP and NADPH.
  Fact 2.4: In the second stage, the light-independent reactions capture and reduce carbon dioxide.

Retrieved items:
<item 1>
Photosynthesis
The process is most productive when the absorption of quanta are equal in both the PSII and PSI , assuring that input energy from the antenna complex is divided
between the PSI and PSII system , which in turn powers the photochemistry . Melvin Calvin works in his photosynthesis laboratory . Robert Hill thought that a
complex of reactions consisting of an intermediate to cytochrome b ( now a plastoquinone ) , another is from cytochrome f to a step in the carbohydrate -
generating mechanisms . These are linked by plastoquinone , which does require energy to reduce cytochrome f for it is a sufficient reductant . Further
experiments to prove that the oxygen developed during the photosynthesis of green plants came from water , were performed by Hill in 1937 and 1939 . He showed
that isolated chloroplasts give off oxygen in the presence of unnatural reducing agents like iron oxalate , ferricyanide or benzoquinone after exposure to light
. The Hill reaction is as follows : 2 H O + 2 A + ( light , chloroplasts ) → 2 AH + O where A is the electron acceptor .
</item 1>

<item 2>
Photosynthesis
In plants , algae and cyanobacteria , long - term energy storage in the form of sugars is produced by a subsequent sequence of light - independent reactions
called the Calvin cycle ; some bacteria use different mechanisms , such as the reverse Krebs cycle , to achieve the same end . In the Calvin cycle , atmospheric
carbon dioxide is incorporated into already existing organic carbon compounds , such as ribulose bisphosphate ( RuBP ) . Using the ATP and NADPH produced by the
light - dependent reactions , the resulting compounds are then reduced and removed to form further carbohydrates , such as glucose . The first photosynthetic
organisms probably evolved early in the evolutionary history of life and most likely used reducing agents such as hydrogen or hydrogen sulfide , rather than
water , as sources of electrons . Cyanobacteria appeared later ; the excess oxygen they produced contributed directly to the oxygenation of the Earth , which
rendered the evolution of complex life possible . Today , the average rate of energy capture by photosynthesis globally is approximately 130 terawatts , which
is about three times the current power consumption of human civilization . Photosynthetic organisms also convert around 100 -- 115 thousand million metric
tonnes of carbon into biomass per year .
</item 2>

<item 3>
Photosynthesis
The source of electrons in green - plant and cyanobacterial photosynthesis is water . Two water molecules are oxidized by four successive charge - separation
reactions by photosystem II to yield a molecule of diatomic oxygen and four hydrogen ions ; the electrons yielded are transferred to a redox - active tyrosine
residue that then reduces the oxidized chlorophyll a ( called P680 ) that serves as the primary light - driven electron donor in the photosystem II reaction
center . That photo receptor is in effect reset and is then able to repeat the absorption of another photon and the release of another photo - dissociated
electron . The oxidation of water is catalyzed in photosystem II by a redox - active structure that contains four manganese ions and a calcium ion ; this oxygen
- evolving complex binds two water molecules and contains the four oxidizing equivalents that are used to drive the water - oxidizing reaction ( Dolai 's S -
state diagrams ) . Ref . Dolai , U ( 2017 ) . `` Chemical Scheme of Water - Splitting Process during Photosynthesis by the way of Experimental Analysis `` .
IOSR Journal of Pharmacy and Biological Sciences .
</item 3>

<item 4>
Photosynthesis
The overall equation for the light - dependent reactions under the conditions of non-cyclic electron flow in green plants is : 2 H O + 2 NADP + 3 ADP + 3 P +
light → 2 NADPH + 2 H + 3 ATP + O Not all wavelengths of light can support photosynthesis . The photosynthetic action spectrum depends on the type of accessory
pigments present . For example , in green plants , the action spectrum resembles the absorption spectrum for chlorophylls and carotenoids with absorption peaks
in violet - blue and red light . In red algae , the action spectrum is blue - green light , which allows these algae to use the blue end of the spectrum to grow
in the deeper waters that filter out the longer wavelengths ( red light ) used by above ground green plants . The non-absorbed part of the light spectrum is
what gives photosynthetic organisms their color ( e.g. , green plants , red algae , purple bacteria ) and is the least effective for photosynthesis in the
respective organisms .
</item 4>

<item 5>
Photosynthesis
In general outline , photosynthesis is the opposite of cellular respiration , in which glucose and other compounds are oxidized to produce carbon dioxide and
water , and to release chemical energy ( an exothermic reaction ) to drive the organism 's metabolism . The two processes , reduction of carbon dioxide to
carbohydrate and then later oxidation of the carbohydrate , are distinct : photosynthesis and cellular respiration take place through a different sequence of
chemical reactions and in different cellular compartments . The general equation for photosynthesis as first proposed by Cornelius van Niel is therefore : CO +
2H A + photons → ( ​ CH O ​ ) + 2A + H O carbon dioxide + electron donor + light energy → carbohydrate + oxidized electron donor + water Since water is used as
the electron donor in oxygenic photosynthesis , the equation for this process is : CO + 2H O + photons → ( CH O ) + O + H O carbon dioxide + water + light
energy → carbohydrate + oxygen + water This equation emphasizes that water is both a reactant in the light - dependent reaction and a product of the light -
independent reaction ,
</item 5>

<item 6>
Photosynthesis
Louis N.M. Duysens and Jan Amesz discovered that chlorophyll a will absorb one light , oxidize cytochrome f , chlorophyll a ( and other pigments ) will absorb
another light , but will reduce this same oxidized cytochrome , stating the two light reactions are in series . Development of the concept In 1893 , Charles
Reid Barnes proposed two terms , photosyntax and photosynthesis , for the biological process of synthesis of complex carbon compounds out of carbonic acid , in
the presence of chlorophyll , under the influence of light . Over time , the term photosynthesis came into common usage as the term of choice . Later discovery
of anoxygenic photosynthetic bacteria and photophosphorylation necessitated redefinition of the term . C3 : C4 photosynthesis Research After WWII at late 1940
at the University of California , Berkeley , the details of photosynthetic carbon metabolism were sorted out by the chemists Melvin Calvin , Andrew Benson ,
James Bassham and a score of students and researchers utilizing the carbon - 14 isotope and paper chromatography techniques .
</item 6>

<item 7>
Photosynthesis
The cyclic reaction takes place only at photosystem I. Once the electron is displaced from the photosystem , the electron is passed down the electron acceptor
molecules and returns to photosystem I , from where it was emitted , hence the name cyclic reaction . Water photolysis Main articles : Photodissociation and
Oxygen evolution The NADPH is the main reducing agent produced by chloroplasts , which then goes on to provide a source of energetic electrons in other cellular
reactions . Its production leaves chlorophyll in photosystem I with a deficit of electrons ( chlorophyll has been oxidized ) , which must be balanced by some
other reducing agent that will supply the missing electron . The excited electrons lost from chlorophyll from photosystem I are supplied from the electron
transport chain by plastocyanin . However , since photosystem II is the first step of the Z - scheme , an external source of electrons is required to reduce its
oxidized chlorophyll a molecules . The source of electrons in green - plant and cyanobacterial photosynthesis is water .
</item 7>

<item 8>
Photosynthesis
An ATP synthase enzyme uses that chemiosmotic potential to make ATP during photophosphorylation , whereas NADPH is a product of the terminal redox reaction in
the Z - scheme . The electron enters a chlorophyll molecule in Photosystem I . There it is further excited by the light absorbed by that photosystem . The
electron is then passed along a chain of electron acceptors to which it transfers some of its energy . The energy delivered to the electron acceptors is used to
move hydrogen ions across the thylakoid membrane into the lumen . The electron is eventually used to reduce the co-enzyme NADP with a H to NADPH ( which has
functions in the light - independent reaction ) ; at that point , the path of that electron ends . The cyclic reaction is similar to that of the non-cyclic ,
but differs in that it generates only ATP , and no reduced NADP ( NADPH ) is created .
</item 8>

<item 9>
Photosynthesis
IOSR Journal of Pharmacy and Biological Sciences . 12 ( 6 ) : 65 - 67 . doi : 10.9790 / 3008 - 1206026567 . ISSN 2319 - 7676 . Photosystem II is the only known
biological enzyme that carries out this oxidation of water . The hydrogen ions released contribute to the transmembrane chemiosmotic potential that leads to ATP
synthesis . Oxygen is a waste product of light - dependent reactions , but the majority of organisms on Earth use oxygen for cellular respiration , including
photosynthetic organisms . Light - independent reactions Calvin cycle Main articles : Calvin cycle , Carbon fixation , and Light - independent reactions In the
light - independent ( or `` dark '' ) reactions , the enzyme RuBisCO captures CO from the atmosphere and , in a process called the Calvin - Benson cycle , it
uses the newly formed NADPH and releases three - carbon sugars , which are later combined to form sucrose and starch .
</item 9>

<item 10>
Photosynthesis
but canceling n water molecules from each side gives the net equation : CO + H O + photons → ( CH O ) + O carbon dioxide + water + light energy → carbohydrate +
oxygen Other processes substitute other compounds ( such as arsenite ) for water in the electron - supply role ; for example some microbes use sunlight to
oxidize arsenite to arsenate : The equation for this reaction is : CO + ( AsO 3 − 3 ) + photons → ( AsO 3 − 4 ) + CO carbon dioxide + arsenite + light energy →
arsenate + carbon monoxide ( used to build other compounds in subsequent reactions ) Photosynthesis occurs in two stages . In the first stage , light -
dependent reactions or light reactions capture the energy of light and use it to make the energy - storage molecules ATP and NADPH . During the second stage ,
the light - independent reactions use these products to capture and reduce carbon dioxide . Most organisms that utilize oxygenic photosynthesis use visible
light for the light - dependent reactions , although at least three use shortwave infrared or , more specifically , far - red radiation . Some organisms employ
even more radical variants of photosynthesis .
</item 10>

<item 11>
Photosynthesis
A highly simplified summary is : 2 glycolate + ATP → 3 - phosphoglycerate + carbon dioxide + ADP + NH The salvaging pathway for the products of RuBisCO
oxygenase activity is more commonly known as photorespiration , since it is characterized by light - dependent oxygen consumption and the release of carbon
dioxide . See also Environment portal Ecology portal Earth sciences portal Metabolism portal Jan Anderson ( scientist ) Artificial photosynthesis Calvin -
Benson cycle Carbon fixation Cellular respiration Chemosynthesis Integrated fluorometer Light - dependent reaction Organic reaction Photobiology Photoinhibition
Photosynthetic reaction center Photosynthetically active radiation Photosystem Photosystem I Photosystem II Quantum biology Radiosynthesis Red edge Vitamin D
Hill reaction References Jump up ^ `` photosynthesis '' . Online Etymology Dictionary . Jump up ^ φῶς . Liddell , Henry George ; Scott , Robert ; A Greek --
English Lexicon at the Perseus Project Jump up ^ σύνθεσις .
</item 11>

<item 12>
Photosynthesis
Light - dependent reactions Light - dependent reactions of photosynthesis at the thylakoid membrane Main article : Light - dependent reactions In the light -
dependent reactions ( mainly three vital reaction steps : ( I ) Hill and Bendall 's Z - scheme of cyclic and non-cyclic reactions , ( II ) Mitchell 's chemi -
osmosis for ATP synthesis and ( III ) Dolai 's S - state diagrams in water - splitting ) , one molecule of the pigment chlorophyll absorbs one photon and loses
one electron . This electron is passed to a modified form of chlorophyll called pheophytin , which passes the electron to a quinone molecule , starting the flow
of electrons down an electron transport chain that leads to the ultimate reduction of NADP to NADPH . In addition , this creates a proton gradient ( energy
gradient ) across the chloroplast membrane , which is used by ATP synthase in the synthesis of ATP . The chlorophyll molecule ultimately regains the electron it
lost when a water molecule is split in a process called photolysis , which releases a dioxygen ( O ) molecule as a waste product .
</item 12>

<item 13>
Photosynthesis
Photosynthesis - wikipedia Photosynthesis Jump to : navigation , search Schematic of photosynthesis in plants . The carbohydrates produced are stored in or used
by the plant . Overall equation for the type of photosynthesis that occurs in plants Composite image showing the global distribution of photosynthesis ,
including both oceanic phytoplankton and terrestrial vegetation . Dark red and blue - green indicate regions of high photosynthetic activity in the ocean and on
land , respectively . Photosynthesis is a process used by plants and other organisms to convert light energy into chemical energy that can later be released to
fuel the organisms ' activities ( energy transformation ) . This chemical energy is stored in carbohydrate molecules , such as sugars , which are synthesized
from carbon dioxide and water -- hence the name photosynthesis , from the Greek φῶς , phōs , `` light '' , and σύνθεσις , synthesis , `` putting together '' .
In most cases , oxygen is also released as a waste product . Most plants , most algae , and cyanobacteria perform photosynthesis ; such organisms are called
photoautotrophs .
</item 13>

<item 14>
Photosynthesis
Cornelis Van Niel made key discoveries explaining the chemistry of photosynthesis . By studying purple sulfur bacteria and green bacteria he was the first to
demonstrate that photosynthesis is a light - dependent redox reaction , in which hydrogen reduces carbon dioxide . Robert Emerson discovered two light reactions
by testing plant productivity using different wavelengths of light . With the red alone , the light reactions were suppressed . When blue and red were combined
, the output was much more substantial . Thus , there were two photosystems , one absorbing up to 600 nm wavelengths , the other up to 700 nm . The former is
known as PSII , the latter is PSI . PSI contains only chlorophyll `` a '' , PSII contains primarily chlorophyll `` a '' with most of the available chlorophyll
`` b '' , among other pigment . These include phycobilins , which are the red and blue pigments of red and blue algae respectively , and fucoxanthol for brown
algae and diatoms .
</item 14>

<item 15>
Photosynthesis
The overall equation for the light - independent reactions in green plants is 3 CO + 9 ATP + 6 NADPH + 6 H → C H O - phosphate + 9 ADP + 8 P + 6 NADP + 3 H O
Overview of the Calvin cycle and carbon fixation Carbon fixation produces the intermediate three - carbon sugar product , which is then converted to the final
carbohydrate products . The simple carbon sugars produced by photosynthesis are then used in the forming of other organic compounds , such as the building
material cellulose , the precursors for lipid and amino acid biosynthesis , or as a fuel in cellular respiration . The latter occurs not only in plants but also
in animals when the energy from plants is passed through a food chain . The fixation or reduction of carbon dioxide is a process in which carbon dioxide
combines with a five - carbon sugar , ribulose 1 , 5 - bisphosphate , to yield two molecules of a three - carbon compound , glycerate 3 - phosphate , also known
as 3 - phosphoglycerate .
</item 15>

<item 16>
Photosynthesis
Z scheme The `` Z scheme '' In plants , light - dependent reactions occur in the thylakoid membranes of the chloroplasts where they drive the synthesis of ATP
and NADPH . The light - dependent reactions are of two forms : cyclic and non-cyclic . In the non-cyclic reaction , the photons are captured in the light -
harvesting antenna complexes of photosystem II by chlorophyll and other accessory pigments ( see diagram at right ) . The absorption of a photon by the antenna
complex frees an electron by a process called photoinduced charge separation . The antenna system is at the core of the chlorophyll molecule of the photosystem
II reaction center . That freed electron is transferred to the primary electron - acceptor molecule , pheophytin . As the electrons are shuttled through an
electron transport chain ( the so - called Z - scheme shown in the diagram ) , it initially functions to generate a chemiosmotic potential by pumping proton
cations ( H ) across the membrane and into the thylakoid space .
</item 16>

<item 17>
Photosynthesis
These are , of course , the light - dependent ' photochemical ' temperature - independent stage , and the light - independent , temperature - dependent stage .
Second , Blackman 's experiments illustrate the concept of limiting factors . Another limiting factor is the wavelength of light . Cyanobacteria , which reside
several meters underwater , can not receive the correct wavelengths required to cause photoinduced charge separation in conventional photosynthetic pigments .
To combat this problem , a series of proteins with different pigments surround the reaction center . This unit is called a phycobilisome . Carbon dioxide levels
and photorespiration Photorespiration As carbon dioxide concentrations rise , the rate at which sugars are made by the light - independent reactions increases
until limited by other factors . RuBisCO , the enzyme that captures carbon dioxide in the light - independent reactions , has a binding affinity for both carbon
dioxide and oxygen . When the concentration of carbon dioxide is high , RuBisCO will fix carbon dioxide . However , if the carbon dioxide concentration is low ,
RuBisCO will bind oxygen instead of carbon dioxide . This process , called photorespiration , uses energy , but does not produce sugars .
</item 17>

<item 18>
Photosynthesis
Therefore , in light , the electron acceptor is reduced and oxygen is evolved . Samuel Ruben and Martin Kamen used radioactive isotopes to determine that the
oxygen liberated in photosynthesis came from the water . Melvin Calvin and Andrew Benson , along with James Bassham , elucidated the path of carbon assimilation
( the photosynthetic carbon reduction cycle ) in plants . The carbon reduction cycle is known as the Calvin cycle , which ignores the contribution of Bassham
and Benson . Many scientists refer to the cycle as the Calvin - Benson Cycle , Benson - Calvin , and some even call it the Calvin - Benson - Bassham ( or CBB )
Cycle . Nobel Prize - winning scientist Rudolph A. Marcus was able to discover the function and significance of the electron transport chain . Otto Heinrich
Warburg and Dean Burk discovered the I - quantum photosynthesis reaction that splits the CO , activated by the respiration . Louis N.M.
</item 18>

<item 19>
Photosynthesis
Photosynthesis is largely responsible for producing and maintaining the oxygen content of the Earth 's atmosphere , and supplies all of the organic compounds
and most of the energy necessary for life on Earth . Although photosynthesis is performed differently by different species , the process always begins when
energy from light is absorbed by proteins called reaction centres that contain green chlorophyll pigments . In plants , these proteins are held inside
organelles called chloroplasts , which are most abundant in leaf cells , while in bacteria they are embedded in the plasma membrane . In these light - dependent
reactions , some energy is used to strip electrons from suitable substances , such as water , producing oxygen gas . The hydrogen freed by the splitting of
water is used in the creation of two further compounds that act as an immediate energy storage means : reduced nicotinamide adenine dinucleotide phosphate (
NADPH ) and adenosine triphosphate ( ATP ) , the `` energy currency '' of cells .
</item 19>

<item 20>
Photosynthesis
Contents ( hide ) 1 Overview 2 Photosynthetic membranes and organelles 3 Light - dependent reactions 3.1 Z scheme 3.2 Water photolysis 4 Light - independent
reactions 4.1 Calvin cycle 4.2 Carbon concentrating mechanisms 4.2. 1 On land 4.2. 2 In water 5 Order and kinetics 6 Efficiency 7 Evolution 7.1 Symbiosis and
the origin of chloroplasts 7.2 Cyanobacteria and the evolution of photosynthesis 8 Discovery 8.1 Development of the concept 8.2 C3 : C4 photosynthesis research
9 Factors 9.1 Light intensity ( irradiance ) , wavelength and temperature 9.2 Carbon dioxide levels and photorespiration 10 See also 11 References 12 Further
reading 12.1 Books 12.2 Papers 13 External links Overview Photosynthesis changes sunlight into chemical energy , splits water to liberate O , and fixes CO into
sugar . Photosynthetic organisms are photoautotrophs , which means that they are able to synthesize food directly from carbon dioxide and water using energy
from light .
</item 20>
=== END ITEM id=b907f963bb7d318f ===
