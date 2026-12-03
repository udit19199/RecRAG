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

This file has 6 items.

=== ITEM id=90c338677405ee80 ===
Gold sentences and facts:
Sentence 0: The Park lies within Świętokrzyskie Voivodeship, in Kielce County (Gmina Bieliny, Gmina Daleszyce, Gmina Górno, Gmina Łagów, Gmina Pierzchnica, Gmina Raków).
  Fact 0.0: The Park lies within Świętokrzyskie Voivodeship.
  Fact 0.1: The Park lies in Kielce County.
  Fact 0.2: The Park lies in Gmina Bieliny, Gmina Daleszyce, Gmina Górno, Gmina Łagów, Gmina Pierzchnica and Gmina Raków.
Sentence 1: Bieliny is a village in Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called Gmina Bieliny. It lies approximately east of the regional capital Kielce.
  Fact 1.0: Bieliny is a village in Kielce County.
  Fact 1.1: Bieliny is in Świętokrzyskie Voivodeship.
  Fact 1.2: Bieliny is in south-central Poland.
  Fact 1.3: Bieliny is the seat of the gmina (administrative district) called Gmina Bieliny.
  Fact 1.4: Bieliny lies approximately east of the regional capital Kielce.

Retrieved items:
<item 1>
Brzyska Wola
Brzyska Wola (, "Brys’ka Volia") is a village in the administrative district of Gmina Kuryłówka, within Leżajsk County, Subcarpathian Voivodeship, in
south-eastern Poland. It lies approximately north-east of Kuryłówka, north-east of Leżajsk, and north-east of the regional capital Rzeszów.
</item 1>

<item 2>
Gmina Bystra-Sidzina
Gmina Bystra-Sidzina is a rural gmina (administrative district) in Sucha County, Lesser Poland Voivodeship, in southern Poland. Its seat is the village of
Bystra; it also contains the village of Sidzina.
</item 2>

<item 3>
Bieliny, Świętokrzyskie Voivodeship
Bieliny is a village in Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called Gmina
Bieliny. It lies approximately east of the regional capital Kielce.
</item 3>

<item 4>
Gmina Miedźno
Gmina Miedźno is a rural gmina (administrative district) in Kłobuck County, Silesian Voivodeship, in southern Poland. Its seat is the village of Miedźno, which
lies approximately north-east of Kłobuck and north of the regional capital Katowice.
</item 4>

<item 5>
Gmina Pabianice
Gmina Pabianice is a rural gmina (administrative district) in Pabianice County, Łódź Voivodeship, in central Poland. Its seat is the town of Pabianice, although
the town is not part of the territory of the gmina.
</item 5>

<item 6>
Gmina Łubnice, Świętokrzyskie Voivodeship
Gmina Łubnice is a rural gmina (administrative district) in Staszów County, Świętokrzyskie Voivodeship, in south-central Poland. Its seat is the village of
Łubnice, which lies approximately south of Staszów and south-east of the regional capital Kielce.
</item 6>

<item 7>
Wojciechowice, Opatów County
Wojciechowice is a village in Opatów County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called
Gmina Wojciechowice. It lies approximately east of Opatów and east of the regional capital Kielce.
</item 7>

<item 8>
Gmina Włodawa
Gmina Włodawa is a rural gmina (administrative district) in Włodawa County, Lublin Voivodeship, in eastern Poland, on the border with Belarus and Ukraine. Its
seat is the town of Włodawa, although the town is not part of the territory of the gmina.
</item 8>

<item 9>
Bibice
Bibice is a village in the administrative district of Gmina Zielonki, within Kraków County, Lesser Poland Voivodeship, in southern Poland. It lies approximately
north of the regional capital Kraków.
</item 9>

<item 10>
Senica District
Senica District ("okres Senica") is a district in the Trnava Region of western Slovakia. The district is relatively rich in natural resources oil, gas, lignite.
It is industrial district, in the late period had been established here new industrial facilities. Senica District in its present borders had been established
in 1996. Administrative, cultural and economic center is its seat and largest town Senica. In Senica District is located spa Smrdáky and of cultural importance
is also basilica in Šaštín.
</item 10>

<item 11>
Kołzin
Kołzin is a settlement in the administrative district of Gmina Sianów, within Koszalin County, West Pomeranian Voivodeship, in north-western Poland. It lies
approximately north of Sianów, north-east of Koszalin, and north-east of the regional capital Szczecin.
</item 11>

<item 12>
Pierzchnianka
Pierzchnianka is a village in the administrative district of Gmina Pierzchnica, within Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It
lies approximately east of Pierzchnica and south-east of the regional capital Kielce.
</item 12>

<item 13>
Beszyce
Beszyce is a village in the administrative district of Gmina Koprzywnica, within Sandomierz County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately west of Koprzywnica, south-west of Sandomierz, and south-east of the regional capital Kielce.
</item 13>

<item 14>
Cisów-Orłowiny Landscape Park
The Park lies within Świętokrzyskie Voivodeship, in Kielce County (Gmina Bieliny, Gmina Daleszyce, Gmina Górno, Gmina Łagów, Gmina Pierzchnica, Gmina Raków).
</item 14>

<item 15>
Brzechów
Brzechów is a village in the administrative district of Gmina Daleszyce, within Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately north-west of Daleszyce and east of south-east of the regional capital Kielce.
</item 15>

<item 16>
Wicimiczki
Wicimiczki () is a village in the administrative district of Gmina Płoty, within Gryfice County, West Pomeranian Voivodeship, in north-western Poland. It lies
approximately north-east of Płoty, south-east of Gryfice, and north-east of the regional capital Szczecin.
</item 16>

<item 17>
Gmina Rędziny
Gmina Rędziny is a rural gmina (administrative district) in Częstochowa County, Silesian Voivodeship, in southern Poland. Its seat is the village of Rędziny,
which lies approximately north-east of Częstochowa and north of the regional capital Katowice.
</item 17>

<item 18>
Borcuchy
Borcuchy is a village in the administrative district of Gmina Bałtów, within Ostrowiec County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately north-west of Bałtów, north-east of Ostrowiec Świętokrzyski, and east of the regional capital Kielce.
</item 18>

<item 19>
Wilczyce, Świętokrzyskie Voivodeship
Wilczyce is a village in Sandomierz County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called
Gmina Wilczyce. It lies approximately north-west of Sandomierz and east of the regional capital Kielce.
</item 19>

<item 20>
Uściszowice
Uściszowice is a village in the administrative district of Gmina Bejsce, within Kazimierza County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately south-east of Bejsce, east of Kazimierza Wielka, and south of the regional capital Kielce.
</item 20>

<item 21>
Gmina Brzeziny, Łódź Voivodeship
Gmina Brzeziny is a rural gmina (administrative district) in Brzeziny County, Łódź Voivodeship, in central Poland. Its seat is the town of Brzeziny, although
the town is not part of the territory of the gmina.
</item 21>

<item 22>
Bülach District
Bülach District ("Bezirk Bülach") is one of 12 districts of the Canton of Zürich in Switzerland, with some 117,000 inhabitants the third largest in the canton.
Its administrative capital is Bülach, the largest municipality is Kloten, the location of Zurich Airport. It includes the Rafzerfeld north of the Rhine, with
Rafz, Wil, Hüntwangen and Wasterkingen.
</item 22>

<item 23>
Gmina Bobrowniki, Silesian Voivodeship
Gmina Bobrowniki is a rural gmina (administrative district) in Będzin County, Silesian Voivodeship, in southern Poland. Its seat is the village of Bobrowniki,
which lies approximately north-west of Będzin and north of the regional capital Katowice.
</item 23>

<item 24>
Widuchowa, West Pomeranian Voivodeship
Widuchowa () is a village in Gryfino County, West Pomeranian Voivodeship, in north-western Poland, close to the German border. It is the seat of the gmina
(administrative district) called Gmina Widuchowa. It lies approximately south-west of Gryfino and south of the regional capital Szczecin.
</item 24>

<item 25>
Szelment
Szelment is a settlement in the administrative district of Gmina Szypliszki, within Suwałki County, Podlaskie Voivodeship, in north-eastern Poland, close to the
border with Lithuania. Szelment is located 15 km north of Suwałki. It is also home to a 1000m cable car line, the second-longest in Poland. It is located 6.0 km
from the nearest city in Lithuania, Salaperaugis.
</item 25>

<item 26>
Świecie County
Świecie County () is a unit of territorial administration and local government (powiat) in Kuyavian-Pomeranian Voivodeship, north-central Poland. It came into
being on January 1, 1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Świecie, which lies
north of Toruń and north-east of Bydgoszcz. The only other town in the county is Nowe, lying north-east of Świecie.
</item 26>

<item 27>
Biłgoraj County
Biłgoraj County () is a unit of territorial administration and local government (powiat) in Lublin Voivodeship, eastern Poland. It was established on January 1,
1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Biłgoraj, which lies south of the regional
capital Lublin. The county contains three other towns: Tarnogród, lying south of Biłgoraj, Józefów, lying east of Biłgoraj, and Frampol, north of Biłgoraj.
</item 27>

<item 28>
Rodnowo
Rodnowo () is a village in the administrative district of Gmina Bartoszyce, within Bartoszyce County, Warmian-Masurian Voivodeship, in northern Poland, close to
the border with the Kaliningrad Oblast of Russia. It lies approximately west of Bartoszyce and north of the regional capital Olsztyn.
</item 28>

<item 29>
Kolonia Wola Szydłowiecka
Kolonia Wola Szydłowiecka is a village in the administrative district of Gmina Bolimów, within Skierniewice County, Łódź Voivodeship, in central Poland. It lies
approximately east of Bolimów, north-east of Skierniewice, and north-east of the regional capital Łódź.
</item 29>

<item 30>
Warsaw
Warsaw remained the capital of the Polish–Lithuanian Commonwealth until 1796, when it was annexed by the Kingdom of Prussia to become the capital of the
province of South Prussia. Liberated by Napoleon's army in 1806, Warsaw was made the capital of the newly created Duchy of Warsaw. Following the Congress of
Vienna of 1815, Warsaw became the centre of the Congress Poland, a constitutional monarchy under a personal union with Imperial Russia. The Royal University of
Warsaw was established in 1816.
</item 30>

<item 31>
Gmina Osina
Gmina Osina is a rural gmina (administrative district) in Goleniów County, West Pomeranian Voivodeship, in north-western Poland. Its seat is the village of
Osina, which lies approximately north-east of Goleniów and north-east of the regional capital Szczecin.
</item 31>

<item 32>
Gmina Szczecinek
Gmina Szczecinek is a rural gmina (administrative district) in Szczecinek County, West Pomeranian Voivodeship, in north-western Poland. Its seat is the town of
Szczecinek, although the town is not part of the territory of the gmina.
</item 32>

<item 33>
Gmina Ujsoły
Gmina Ujsoły is a rural gmina (administrative district) in Żywiec County, Silesian Voivodeship, in southern Poland, on the Slovak border. Its seat is the
village of Ujsoły, which lies approximately south of Żywiec and south of the regional capital Katowice.
</item 33>

<item 34>
Siedleczko
Siedleczko () is a village in the administrative district of Gmina Wągrowiec, within Wągrowiec County, Greater Poland Voivodeship, in west-central Poland. It
lies approximately north-east of Wągrowiec and north-east of the regional capital Poznań.
</item 34>

<item 35>
Gmina Waśniów
Gmina Waśniów is a rural gmina (administrative district) in Ostrowiec County, Świętokrzyskie Voivodeship, in south-central Poland. Its seat is the village of
Waśniów, which lies approximately west of Ostrowiec Świętokrzyski and east of the regional capital Kielce.
</item 35>

<item 36>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 36>

<item 37>
Gmina Lubrza, Opole Voivodeship
Gmina Lubrza is a rural gmina (administrative district) in Prudnik County, Opole Voivodeship, in south-western Poland, on the Czech border. Its seat is the
village of Lubrza, which lies approximately east of Prudnik and south-west of the regional capital Opole.
</item 37>

<item 38>
Łabędziów
Łabędziów is a village in the administrative district of Gmina Morawica, within Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately east of Morawica and south of the regional capital Kielce.
</item 38>

<item 39>
Prandocin-Iły
Prandocin-Iły is a village in the administrative district of Gmina Słomniki, within Kraków County, Lesser Poland Voivodeship, in southern Poland. It lies
approximately north of Słomniki and north-east of the regional capital Kraków.
</item 39>

<item 40>
Gmina Elbląg
Gmina Elbląg is a rural gmina (administrative district) in Elbląg County, Warmian-Masurian Voivodeship, in northern Poland. Its seat is the town of Elbląg,
although the town is not part of the territory of the gmina.
</item 40>

<item 41>
Gmina Sokołów Podlaski
Gmina Sokołów Podlaski is a rural gmina (administrative district) in Sokołów County, Masovian Voivodeship, in east-central Poland. Its seat is the town of
Sokołów Podlaski, although the town is not part of the territory of the gmina.
</item 41>

<item 42>
Czarnogłowy
Czarnogłowy () is a village in the administrative district of Gmina Przybiernów, within Goleniów County, West Pomeranian Voivodeship, in north-western Poland.
It lies approximately east of Przybiernów, north of Goleniów, and north-east of the regional capital Szczecin.
</item 42>

<item 43>
Wojkowo
Wojkowo () is a village in the administrative district of Gmina Bisztynek, within Bartoszyce County, Warmian-Masurian Voivodeship, in northern Poland. It lies
approximately north-east of Bisztynek, south-east of Bartoszyce, and north-east of the regional capital Olsztyn.
</item 43>

<item 44>
Bondary
Bondary is a village in the administrative district of Gmina Michałowo, within Białystok County, Podlaskie Voivodeship, in north-eastern Poland, close to the
border with Belarus. It lies approximately south-east of Michałowo and south-east of the regional capital Białystok.
</item 44>

<item 45>
Minsk Region
Minsk Region or Minsk Voblasć or Minsk Oblast (, "Minskaja vobłasć" ; , "Minskaja oblastj") is one of the regions of Belarus. Its administrative center is
Minsk, although it is a separate administrative territorial entity of Belarus. As of 2011, the region's population is 1,411,500.
</item 45>

<item 46>
Goląsza Dolna
Goląsza Dolna is a village in the administrative district of Gmina Psary, within Będzin County, Silesian Voivodeship, in southern Poland. It lies approximately
north of Psary, north of Będzin, and north-east of the regional capital Katowice.
</item 46>

<item 47>
Obice
Obice is a village in the administrative district of Gmina Morawica, within Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately south of Morawica and south of the regional capital Kielce.
</item 47>

<item 48>
Gmina Bełchatów
Gmina Bełchatów is a rural gmina (administrative district) in Bełchatów County, Łódź Voivodeship, in central Poland. Its seat is the town of Bełchatów, although
the town is not part of the territory of the gmina.
</item 48>

<item 49>
Białystok
Białystok, like other major cities in Poland, is a city county (). The Legislative power in the city is vested in the unicameral Białystok City Council (),
which has 28 members. Council members are elected directly every four years, one of whom is the mayor, or President of Białystok (). Like most legislative
bodies, the City Council divides itself into committees which have the oversight of various functions of the city government. Bills passed by a simple majority
are sent to the mayor, who may sign them into law. If the mayor vetoes a bill, the Council has 30 days to override the veto by a two-thirds majority vote. The
current President of Białystok, elected for his first term in 2006, is Tadeusz Truskolaski won the elections as the Civic Platform's candidate, however, he has
no official connection with the party. In the first round of the elections he received 49% of the votes (42,889 votes altogether). In the later runoff he
defeated his rival candidate Marek Kozlowski from Law and Justice (), receiving 67% of the votes cast (53,018 votes).
</item 49>

<item 50>
Sielpia Wielka
Sielpia Wielka is a village in the administrative district of Gmina Końskie, within Końskie County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately south-west of Końskie and north-west of the regional capital Kielce.
</item 50>
=== END ITEM id=90c338677405ee80 ===

=== ITEM id=c0dd3453cd6cf822 ===
Gold sentences and facts:
Sentence 0: A referee may stop the match when they or official ring physician decides that a wrestler cannot safely continue the match. This may be decided if the wrestler cannot continue the match due to an injury. At the Great American Bash in 2008, Chris Jericho was declared the winner of a match against Shawn Michaels when Michaels could not defend himself due to excessive blood loss and impaired vision. At NXT TakeOver: Rival in 2015, the referee stopped the match when Sami Zayn could not defend himself due to an injury sustained against Kevin Owens for the NXT Championship.
  Fact 0.0: A referee may stop the match when they or the official ring physician decides that a wrestler cannot safely continue the match.
  Fact 0.1: A referee may stop a match when a wrestler cannot continue the match due to an injury.
  Fact 0.2: At the Great American Bash in 2008, Chris Jericho was declared the winner of a match against Shawn Michaels.
  Fact 0.3: Shawn Michaels could not defend himself due to excessive blood loss and impaired vision in that match.
  Fact 0.4: At NXT TakeOver: Rival in 2015, the referee stopped the match when Sami Zayn could not defend himself due to an injury.
  Fact 0.5: Sami Zayn was injured in a match against Kevin Owens for the NXT Championship.
  Fact 0.6: The injury Sami Zayn sustained was from the match against Kevin Owens for the NXT Championship.
Sentence 1: A Lion's Tale: Around the World in Spandex is an autobiography of professional wrestler, Chris Jericho. It details his life from his early years, to his début for World Wrestling Entertainment (WWE), on August 9, 1999. The book is followed by a sequel, "", which was released in 2011. A second sequel, "Best in the World (At What I Have No Idea)", was released in 2014.
  Fact 1.0: A Lion's Tale: Around the World in Spandex is an autobiography of professional wrestler Chris Jericho.
  Fact 1.1: A Lion's Tale: Around the World in Spandex details Chris Jericho's life from his early years to his debut for World Wrestling Entertainment (WWE) on August 9, 1999.
  Fact 1.2: A Lion's Tale: Around the World in Spandex is followed by a sequel, which was released in 2011.
  Fact 1.3: A second sequel to A Lion's Tale, 'Best in the World (At What I Have No Idea)', was released in 2014.

Retrieved items:
<item 1>
A Lion Among Men
A Lion Among Men is the third novel in Gregory Maguire's "The Wicked Years" and was released in the UK on October 2, 2008, October 8 in the US, and on October
14, 2008 in the rest of Europe.
</item 1>

<item 2>
Prizes (novel)
Prizes is a 1995 novel written by Erich Segal. It tells stories of three principal characters: Adam Coopersmith (a genius immunologist), Sandy Raven (a cell
biologist bitter from betrayal), and Isabel Da Costa (a child prodigy who goes on to win a Nobel Prize in Physics).
</item 2>

<item 3>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 3>

<item 4>
A Lion's Tale
A Lion's Tale: Around the World in Spandex is an autobiography of professional wrestler, Chris Jericho. It details his life from his early years, to his début
for World Wrestling Entertainment (WWE), on August 9, 1999. The book is followed by a sequel, "", which was released in 2011. A second sequel, "Best in the
World (At What I Have No Idea)", was released in 2014.
</item 4>

<item 5>
Lair of the Lion
Lair of the Lion is a paranormal/romance written by American author Christine Feehan. Unlike most for her other works, this novel is not part of an ongoing
series and isn’t set in the present day. "Lair of the Lion" is set in Italy.
</item 5>

<item 6>
The Lord of the Rings
In 1957, The Lord of the Rings was awarded the International Fantasy Award. Despite its numerous detractors, the publication of the Ace Books and Ballantine
paperbacks helped The Lord of the Rings become immensely popular in the United States in the 1960s. The book has remained so ever since, ranking as one of the
most popular works of fiction of the twentieth century, judged by both sales and reader surveys. In the 2003 ``Big Read ''survey conducted in Britain by the
BBC, The Lord of the Rings was found to be the`` Nation's best - loved book''. In similar 2004 polls both Germany and Australia also found The Lord of the Rings
to be their favourite book. In a 1999 poll of Amazon.com customers, The Lord of the Rings was judged to be their favourite ``book of the millennium ''. The Lord
of the Rings was awarded the Prometheus Hall of Fame Award in 2009.
</item 6>

<item 7>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 7>

<item 8>
Ali Vincent
Alison "Ali" Vincent is the winner of the of the fitness reality television show "The Biggest Loser", which aired in early 2008. Vincent's in-competition weight
loss of 112 pounds earned her a $250,000 prize, and the first win by a female of a United States "The Biggest Loser" season. Vincent is to be featured as a
spokeswoman in print and television advertisements for fitness center chain 24 Hour Fitness, Biggest Loser ProteinG manufactured by Designer Whey and Infinity
Insurance.
</item 8>

<item 9>
Born a Lion
Born A Lion is the debut album by Canadian rock band Danko Jones. The album debuted at #51 on the Canadian Albums Chart.
</item 9>

<item 10>
The Faithful Spy
The Faithful Spy is a novel by "New York Times" reporter Alex Berenson. The novel won an Edgar award for Best First novel. It was published in 2006 by Random
House and deals with the September 11th terrorist attacks.
</item 10>
=== END ITEM id=c0dd3453cd6cf822 ===

=== ITEM id=a9a58e195db35554 ===
Gold sentences and facts:
Sentence 0: Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
  Fact 0.0: Sebastian Cabot (1474 – December 1557) was an Italian explorer.
  Fact 0.1: Sebastian Cabot was likely born in the Venetian Republic.
  Fact 0.2: Sebastian Cabot was the son of Italian explorer John Cabot (Giovanni Caboto).
  Fact 0.3: Sebastian Cabot's mother was Mattea, the Venetian wife of John Cabot.
Sentence 1: Paula Santiago (born 1969 in Guadalajara) is a Mexican mixed media artist whose works have been displayed at the Monterrey Museum of Modern Art and several galleries in Europe and North America. Most of her work stands out by being made with her own blood and hair.
  Fact 1.0: Paula Santiago was born in 1969 in Guadalajara.
  Fact 1.1: Paula Santiago is a Mexican mixed media artist.
  Fact 1.2: Paula Santiago's works have been displayed at the Monterrey Museum of Modern Art.
  Fact 1.3: Paula Santiago's works have been displayed at several galleries in Europe and North America.
  Fact 1.4: Most of Paula Santiago's work is made with her own blood and hair.
Sentence 2: Manuel Balbi (born March 13, 1978, Guadalajara, Jalisco, Mexico), is a Mexican actor, known for Seres: Genesis (2010), Casi treinta (2014) and Agua y aceite (2002).
  Fact 2.0: Manuel Balbi was born on March 13, 1978, in Guadalajara, Jalisco, Mexico.
  Fact 2.1: Manuel Balbi is a Mexican actor.
  Fact 2.2: Manuel Balbi is known for Seres: Genesis (2010).
  Fact 2.3: Manuel Balbi is known for Casi treinta (2014).
  Fact 2.4: Manuel Balbi is known for Agua y aceite (2002).
Sentence 3: John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site. However, alternative locations have also been proposed.
  Fact 3.0: John Cabot (Italian: Giovanni Caboto) lived from c. 1450 to c. 1500.
  Fact 3.1: John Cabot was a Venetian navigator and explorer.
  Fact 3.2: John Cabot's 1497 discovery of the coast of North America was made under the commission of Henry VII of England.
  Fact 3.3: John Cabot's 1497 discovery was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century.
  Fact 3.4: The Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site, to mark the 500th anniversary of Cabot's expedition.
  Fact 3.5: Alternative locations for Cabot's first landing site have also been proposed.

Retrieved items:
<item 1>
John Cabot
John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the
commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To
mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as
representing Cabot's first landing site. However, alternative locations have also been proposed.
</item 1>

<item 2>
Vicente Yáñez Pinzón
Vicente Yáñez Pinzón (; Palos de la Frontera, Spain, c. 1462 – after 1514) was a Spanish navigator, explorer, and "conquistador", the younger of the Pinzón
brothers. Along with his older brother, Martín Alonso Pinzón ("c." 1441 – "c." 1493), who captained the "Pinta", he sailed with Christopher Columbus on the
first voyage to the New World, in 1492, as captain of the "Niña".
</item 2>

<item 3>
Northwest Passage
The first recorded attempt to discover the Northwest Passage was the east - west voyage of John Cabot in 1497, sent by Henry VII in search of a direct route to
the Orient. In 1524, Charles V sent Estêvão Gomes to find a northern Atlantic passage to the Spice Islands. An English expedition was launched in 1576 by Martin
Frobisher, who took three trips west to what is now the Canadian Arctic in order to find the passage. Frobisher Bay, which he first charted, is named after him.
</item 3>

<item 4>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 4>

<item 5>
Manuel Balbi
Manuel Balbi (born March 13, 1978, Guadalajara, Jalisco, Mexico), is a Mexican actor, known for Seres: Genesis (2010), Casi treinta (2014) and Agua y aceite
(2002).
</item 5>

<item 6>
Sebastian Cabot (explorer)
Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of
Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
</item 6>

<item 7>
Pedro Álvares Cabral
His fleet of 13 ships sailed far into the western Atlantic Ocean, perhaps intentionally, where he made landfall on what he initially assumed to be a large
island. As the new land was within the Portuguese sphere according to the Treaty of Tordesillas, Cabral claimed it for the Portuguese Crown. He explored the
coast, realizing that the large land mass was probably a continent, and dispatched a ship to notify King Manuel I of the new territory. The continent was South
America, and the land he had claimed for Portugal later came to be known as Brazil. The fleet reprovisioned and then turned eastward to resume the journey to
India.
</item 7>

<item 8>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 8>

<item 9>
British Empire
The foundations of the British Empire were laid when England and Scotland were separate kingdoms. In 1496 King Henry VII of England, following the successes of
Spain and Portugal in overseas exploration, commissioned John Cabot to lead a voyage to discover a route to Asia via the North Atlantic. Cabot sailed in 1497,
five years after the European discovery of America, and although he successfully made landfall on the coast of Newfoundland (mistakenly believing, like
Christopher Columbus, that he had reached Asia), there was no attempt to found a colony. Cabot led another voyage to the Americas the following year but nothing
was heard of his ships again.
</item 9>

<item 10>
Pedro Álvares Cabral
Pedro Álvares Cabral (European Portuguese: (ˈpeðɾu ˈaɫvɐr (ɨ) ʃ kɐˈβɾaɫ) or Brazilian Portuguese: (ˈpedɾu ˈawvaɾis kaˈbɾaw); c. 1467 or 1468 -- c. 1520) was a
Portuguese nobleman, military commander, navigator and explorer regarded as the European discoverer of Brazil. In 1500 Cabral conducted the first substantial
exploration of the northeast coast of South America and claimed it for Portugal. While details of Cabral's early life remain unclear, it is known that he came
from a minor noble family and received a good education. He was appointed to head an expedition to India in 1500, following Vasco da Gama's newly - opened route
around Africa. The undertaking had the aim of returning with valuable spices and of establishing trade relations in India -- bypassing the monopoly on the spice
trade then in the hands of Arab, Turkish and Italian merchants.
</item 10>
=== END ITEM id=a9a58e195db35554 ===

=== ITEM id=647612b5f04b3a4c ===
Gold sentences and facts:
Sentence 0: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 0.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 0.1: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 0.2: Ibn Saud united the four regions into a single state.
  Fact 0.3: Ibn Saud united the four regions through a series of conquests beginning in 1902 with the capture of Riyadh.
  Fact 0.4: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 0.5: Saudi Arabia has since been an absolute monarchy.
  Fact 0.6: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 0.7: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 0.8: The global spread of the Wahhabi movement is largely financed by the oil and gas trade.
  Fact 0.9: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 0.10: The name 'the Land of the Two Holy Mosques' refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 0.11: Mecca and Medina are the two holiest places in Islam.
  Fact 0.12: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 0.13: As of 2013, 20 million of Saudi Arabia's population were Saudi nationals.
  Fact 0.14: As of 2013, 8 million of Saudi Arabia's population were foreigners.
  Fact 0.15: As of 2017, Saudi Arabia's population is 33 million.
  Fact 0.16: The state's official language is Arabic.
Sentence 1: Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
  Fact 1.0: Shiraz is the economic center of southern Iran.
  Fact 1.1: The second half of the 19th century witnessed economic developments that greatly changed the economy of Shiraz.
  Fact 1.2: The opening of the Suez Canal in 1869 allowed extensive import into southern Iran of inexpensive European factory-made goods.
  Fact 1.3: The inexpensive European goods came either directly from Europe or via India.
  Fact 1.4: Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton.
  Fact 1.5: Many of these export crops passed through Shiraz on their way to the Persian Gulf.
  Fact 1.6: Iranian long-distance merchants from Fars developed marketing networks for these commodities.
  Fact 1.7: Iranian merchants from Fars established trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.
  Fact 1.8: Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice.
  Fact 1.9: Industries in Shiraz such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate.
  Fact 1.10: Shiraz has a major oil refinery.
  Fact 1.11: Shiraz is a major center for Iran's electronic industries.
  Fact 1.12: 53% of Iran's electronic investment has been centered in Shiraz.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 2.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 2.4: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 2.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 2.6: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 2.7: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.8: Because Saudi Arabia's boundaries are undefined, the exact size of the country remains unknown.
  Fact 2.9: The Saudi government estimates the country's area at 2,217,949 square kilometres.
  Fact 2.10: Other reputable estimates put the country's area between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 2.11: Less than 1% of the total area of Saudi Arabia is suitable for cultivation.
  Fact 2.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
  Fact 3.0: 'Middle East' prevailed over 'Near East' after 'Near East' fell into disgrace in diplomatic and military circles.
  Fact 3.1: 'Near East' continues in some circles at the discretion of the defining agency or academic department.
  Fact 3.2: 'Near East' and 'Middle East' are not generally considered distinct regions as they were at their original definition.

Retrieved items:
<item 1>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 1>

<item 2>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 2>

<item 3>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 3>

<item 4>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 4>

<item 5>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 5>

<item 6>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 6>

<item 7>
Shiraz
Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of
Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from
Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed
through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing
trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus
fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has
a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
</item 7>

<item 8>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 8>

<item 9>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 9>

<item 10>
Mediterranean Basin
In biogeography, the Mediterranean Basin  (also known as the Mediterranean region or sometimes Mediterranea) is the region of lands around the Mediterranean Sea
that have a Mediterranean climate, with mild, rainy winters and hot, dry summers, which supports characteristic Mediterranean forests, woodlands, and scrub
vegetation.
</item 10>
=== END ITEM id=647612b5f04b3a4c ===

=== ITEM id=ed5dcc879a0bd596 ===
Gold sentences and facts:
Sentence 0: Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of scientific works of the Hellenistic Era.
  Fact 0.0: Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun.
  Fact 0.1: Heliocentrism places the Sun at the center of the Solar System.
  Fact 0.2: Historically, heliocentrism was opposed to geocentrism.
  Fact 0.3: Geocentrism placed the Earth at the center.
  Fact 0.4: The notion that the Earth revolves around the Sun was proposed as early as the 3rd century BC by Aristarchus of Samos.
  Fact 0.5: At least in the medieval world, Aristarchus's heliocentrism attracted little attention.
  Fact 0.6: The little attention may have been because of the loss of scientific works of the Hellenistic Era.
Sentence 1: Solgränd (Swedish: "Sun Alley") is an alley in Gamla stan, the old town of Stockholm, Sweden. It connects the Stortorget square to the street Prästgatan. It is a parallel street to Storkyrkobrinken, Ankargränd, Spektens gränd, and Kåkbrinken.
  Fact 1.0: Solgränd (Swedish: "Sun Alley") is an alley in Gamla stan, the old town of Stockholm, Sweden.
  Fact 1.1: Solgränd connects the Stortorget square to the street Prästgatan.
  Fact 1.2: Solgränd is a parallel street to Storkyrkobrinken, Ankargränd, Spektens gränd, and Kåkbrinken.

Retrieved items:
<item 1>
Sun
The Sun is the star at the center of the Solar System. It is a nearly perfect sphere of hot plasma, with internal convective motion that generates a magnetic
field via a dynamo process. It is by far the most important source of energy for life on Earth. Its diameter is about 1.39 million kilometers, i.e. 109 times
that of Earth, and its mass is about 330,000 times that of Earth, accounting for about 99.86% of the total mass of the Solar System. About three quarters of the
Sun's mass consists of hydrogen (~ 73%); the rest is mostly helium (~ 25%), with much smaller quantities of heavier elements, including oxygen, carbon, neon,
and iron.
</item 1>

<item 2>
GD 40
GD 40 is a white dwarf in the constellation Cetus. The star's spectrum has been found to show traces of external of metal contamination due to disruption of an
extrasolar dwarf planet or an asteroid. The disrupted object should have had roughly the same mass of the Solar System asteroid 3 Juno.
</item 2>

<item 3>
Solgränd
Solgränd (Swedish: "Sun Alley") is an alley in Gamla stan, the old town of Stockholm, Sweden. It connects the Stortorget square to the street Prästgatan. It is
a parallel street to Storkyrkobrinken, Ankargränd, Spektens gränd, and Kåkbrinken.
</item 3>

<item 4>
Charles T. Kowal
Charles Thomas Kowal (November 8, 1940 – November 28, 2011) was an American astronomer known for his observations and discoveries in the Solar System. As a
staff astronomer at Caltech's Mount Wilson and Palomar Mountain observatories between 1961 and 1984, he found the first of a new class of Solar System objects,
the centaurs, discovered two moons of the planet Jupiter, and discovered or co-discovered a number of asteroids, comets and supernovae. He was awarded the James
Craig Watson Medal for his contributions to astronomy in 1979.
</item 4>

<item 5>
NGC 210
NGC 210 is a barred spiral galaxy located roughly 67 million light-years from the Solar System in the constellation Cetus. It was discovered on October 3, 1785
by William Herschel and later added to the New General Catalogue.
</item 5>

<item 6>
Nebular hypothesis
The nebular hypothesis is the most widely accepted model in the field of cosmogony to explain the formation and evolution of the Solar System (as well as other
planetary systems). It suggests that the Solar System formed from nebulous material. The theory was developed by Immanuel Kant and published in his Allgemeine
Naturgeschichte und Theorie des Himmels (``Universal Natural History and Theory of the Heavens ''), published in 1755. Originally applied to the Solar System,
the process of planetary system formation is now thought to be at work throughout the Universe. The widely accepted modern variant of the nebular hypothesis is
the solar nebular disk model (SNDM) or solar nebular model. It offered explanations for a variety of properties of the Solar System, including the nearly
circular and coplanar orbits of the planets, and their motion in the same direction as the Sun's rotation. Some elements of the original nebular hypothesis are
echoed in modern theories of planetary formation, but most elements have been superseded.
</item 6>

<item 7>
Nebular hypothesis
The birth of the modern widely accepted theory of planetary formation -- the solar nebular disk model (SNDM) -- can be traced to the Soviet astronomer Victor
Safronov. His 1969 book Evolution of the protoplanetary cloud and formation of the Earth and the planets, which was translated to English in 1972, had a long -
lasting effect on the way scientists think about the formation of the planets. In this book almost all major problems of the planetary formation process were
formulated and some of them solved. Safronov's ideas were further developed in the works of George Wetherill, who discovered runaway accretion. While originally
applied only to the Solar System, the SNDM was subsequently thought by theorists to be at work throughout the Universe; as of 1 December 2017 astronomers have
discovered 3,710 extrasolar planets in our galaxy.
</item 7>

<item 8>
Hellenistic period
Astronomers like Hipparchus (c. 190 – c. 120 BC) built upon the measurements of the Babylonian astronomers before him, to measure the precession of the Earth.
Pliny reports that Hipparchus produced the first systematic star catalog after he observed a new star (it is uncertain whether this was a nova or a comet) and
wished to preserve astronomical record of the stars, so that other new stars could be discovered. It has recently been claimed that a celestial globe based on
Hipparchus's star catalog sits atop the broad shoulders of a large 2nd-century Roman statue known as the Farnese Atlas. Another astronomer, Aristarchos of Samos
developed a heliocentric system.
</item 8>

<item 9>
Solis Glacier
Solis Glacier is a glacier on Greenwich Island in the South Shetland Islands, Antarctica extending 2.8 km in southeast-northwest direction and 1.8 km in
southwest-northeast direction and draining the north slopes of Breznik Heights to flow northwestwards into Yankee Harbour.
</item 9>

<item 10>
2997 Cabrera
It was discovered by the Felix Aguilar Observatory at Leoncito Astronomical Complex, Argentina, on 17 June 1974. It orbits the Sun in the central main-belt at a
distance of 2.0–3.1 AU once every 4 years and 1 month (1,492 days). Its orbit has an eccentricity of 0.20 and an inclination of 7° with respect to the ecliptic.
</item 10>
=== END ITEM id=ed5dcc879a0bd596 ===

=== ITEM id=bb420066567b2728 ===
Gold sentences and facts:
Sentence 0: Maya Kuzminichna Kopitseva (; May 18, 1924, in Gagry, Abkhazia, USSR – June 6, 2005, in Saint Petersburg) was a Soviet Russian still-life painter and an Honored Artist of the RSFSR who lived and worked in Leningrad - Saint Petersburg. She was a member of the Saint Petersburg Union of Artists, which before 1992 was the Leningrad branch of Union of Artists of the Russian Federation, and was regarded as one of the major representatives of the Leningrad school of painting.
  Fact 0.0: Maya Kuzminichna Kopitseva was born on May 18, 1924, in Gagry, Abkhazia, USSR.
  Fact 0.1: Maya Kuzminichna Kopitseva died on June 6, 2005, in Saint Petersburg.
  Fact 0.2: Maya Kuzminichna Kopitseva was a Soviet Russian still-life painter.
  Fact 0.3: Maya Kuzminichna Kopitseva was an Honored Artist of the RSFSR.
  Fact 0.4: Maya Kuzminichna Kopitseva lived and worked in Leningrad, now Saint Petersburg.
  Fact 0.5: Maya Kuzminichna Kopitseva was a member of the Saint Petersburg Union of Artists.
  Fact 0.6: Before 1992, the Saint Petersburg Union of Artists was the Leningrad branch of the Union of Artists of the Russian Federation.
  Fact 0.7: Maya Kuzminichna Kopitseva was regarded as one of the major representatives of the Leningrad school of painting.
Sentence 1: Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires. Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
  Fact 1.0: Trotsky and others believed that the revolution could only succeed in Russia as part of a world revolution.
  Fact 1.1: Lenin wrote extensively on the matter of world revolution.
  Fact 1.2: Lenin famously declared that imperialism was the highest stage of capitalism.
  Fact 1.3: After Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union.
  Fact 1.4: Stalin's 'socialism in one country' created the model for subsequent inward-looking Stalinist states.
  Fact 1.5: Stalin's 'socialism in one country' purged the early Internationalist elements.
  Fact 1.6: The internationalist tendencies of the early revolution were abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War.
  Fact 1.7: With the beginning of the new era, the after-Stalin period called the 'thaw', in the late 1950s.
  Fact 1.8: Nikita Khrushchev, the new political leader in the late 1950s, put even more pressure on Soviet-American relations.
  Fact 1.9: Nikita Khrushchev started a new wave of anti-imperialist propaganda.
  Fact 1.10: In his speech on the UN conference in 1960, Khrushchev announced the continuation of the war on imperialism.
  Fact 1.11: Khrushchev stated that soon the people of different countries will come together and overthrow their imperialist leaders.
  Fact 1.12: The Soviet Union declared itself anti-imperialist.
  Fact 1.13: Critics argue that the Soviet Union exhibited tendencies common to historic empires.
  Fact 1.14: Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states.
  Fact 1.15: It has been argued that the USSR practiced colonialism as did other imperial powers.
  Fact 1.16: It has been argued that the USSR was carrying on the old Russian tradition of expansion and control.
  Fact 1.17: Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist facade.
  Fact 1.18: The ideas of imperialism were widely spread in action on the higher levels of government.
  Fact 1.19: Non-Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of Russian imperialism and colonialism.
Sentence 2: On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise of the UN".
  Fact 2.0: Two days after the KPA invaded, on 27 June 1950, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait.
  Fact 2.1: The Truman dispatch of the Seventh Fleet was three months before the Chinese entered the war.
  Fact 2.2: The Truman dispatch of the Seventh Fleet was meant to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC).
  Fact 2.3: On 4 August 1950, the PRC invasion of Taiwan had been aborted.
  Fact 2.4: On 4 August 1950, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan invasion force was reorganized into the PLA North East Frontier Force.
  Fact 2.5: China justified its entry into the war as a response to 'American aggression in the guise of the UN'.

Retrieved items:
<item 1>
History of Korea
After the end of WWII in 1945, the Allies divided the country into a northern area, protected by the Soviets, and a southern area protected primarily by the
United States. In 1948, when the powers failed to agree on the formation of a single government, this partition became the modern states of North and South
Korea. The peninsula was divided at the 38th Parallel: the ``Republic of Korea ''was created in the south, with the backing of the US and Western Europe, and
the`` Democratic People's Republic of Korea'' in the north, with the backing of the Soviets and the communist People's Republic of China. The new premier of
North Korea, Kim il - Sung launched the Korean War in 1950 in an attempt to reunify the country under Communist rule. After immense material and human
destruction, the conflict ended with a cease - fire in 1953. The two nations officially remain at war because a peace treaty was never signed. Both states were
accepted into the United Nations in 1991.
</item 1>

<item 2>
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 2>

<item 3>
Korean War
On 25 June 1950, the United Nations Security Council unanimously condemned the North Korean invasion of the Republic of Korea, with UN Security Council
Resolution 82. The Soviet Union, a veto-wielding power, had boycotted the Council meetings since January 1950, protesting that the Republic of China (Taiwan),
not the People's Republic of China, held a permanent seat in the UN Security Council. After debating the matter, the Security Council, on 27 June 1950,
published Resolution 83 recommending member states provide military assistance to the Republic of Korea. On 27 June President Truman ordered U.S. air and sea
forces to help the South Korean regime. On 4 July the Soviet Deputy Foreign Minister accused the United States of starting armed intervention on behalf of South
Korea.
</item 3>

<item 4>
Korean War
The Chinese intervention in late October 1950 bolstered the Korean People's Air Force (KPAF) of North Korea with the MiG-15, one of the world's most advanced
jet fighters. The fast, heavily armed MiG outflew first-generation UN jets such as the F-80 (United States Air Force) and Gloster Meteors (Royal Australian Air
Force), posing a real threat to B-29 Superfortress bombers even under fighter escort. Fearful of confronting the United States directly, the Soviet Union denied
involvement of their personnel in anything other than an advisory role, but air combat quickly resulted in Soviet pilots dropping their code signals and
speaking over the wireless in Russian. This known direct Soviet participation was a casus belli that the UN Command deliberately overlooked, lest the war for
the Korean peninsula expand to include the Soviet Union, and potentially escalate into atomic warfare.
</item 4>

<item 5>
Korean War
Korea was ruled by Imperial Japan from 1910 until the closing days of World War II. In August 1945, the Soviet Union declared war on Imperial Japan, as a result
of an agreement with the United States, and liberated Korea north of the 38th parallel. U.S. forces subsequently moved into the south. By 1948, as a product of
the Cold War between the Soviet Union and the United States, Korea was split into two regions, with separate governments. Both claimed to be the legitimate
government of all of Korea, and neither accepted the border as permanent. The conflict escalated into open warfare when North Korean forces -- supported by the
Soviet Union and China -- moved into the south on 25 June 1950. On 27 June, the United Nations Security Council authorized the formation and dispatch of UN
forces to Korea to repel what was recognized as a North Korean invasion. Twenty - one countries of the United Nations eventually contributed to the UN force,
with the United States providing 88% of the UN's military personnel.
</item 5>

<item 6>
Korean War
A major consideration was the possible Soviet reaction in the event that the US intervened. The Truman administration was fretful that a war in Korea was a
diversionary assault that would escalate to a general war in Europe once the United States committed in Korea. At the same time, "[t]here was no suggestion from
anyone that the United Nations or the United States could back away from [the conflict]". Yugoslavia–a possible Soviet target because of the Tito-Stalin
Split—was vital to the defense of Italy and Greece, and the country was first on the list of the National Security Council's post-North Korea invasion list of
"chief danger spots". Truman believed if aggression went unchecked a chain reaction would be initiated that would marginalize the United Nations and encourage
Communist aggression elsewhere. The UN Security Council approved the use of force to help the South Koreans and the US immediately began using what air and
naval forces that were in the area to that end. The Administration still refrained from committing on the ground because some advisers believed the North
Koreans could be stopped by air and naval power alone.
</item 6>

<item 7>
Imperialism
Cultural imperialism is when a country's influence is felt in social and cultural circles, i.e. its soft power, such that it changes the moral, cultural and
societal worldview of another. This is more than just "foreign" music, television or film becoming popular with young people, but that popular culture changing
their own expectations of life and their desire for their own country to become more like the foreign country depicted. For example, depictions of opulent
American lifestyles in the soap opera Dallas during the Cold War changed the expectations of Romanians; a more recent example is the influence of smuggled South
Korean drama series in North Korea. The importance of soft power is not lost on authoritarian regimes, fighting such influence with bans on foreign popular
culture, control of the internet and unauthorised satellite dishes etc. Nor is such a usage of culture recent, as part of Roman imperialism local elites would
be exposed to the benefits and luxuries of Roman culture and lifestyle, with the aim that they would then become willing participants.
</item 7>

<item 8>
Imperialism
During the First Sino-Japanese War in 1894, Japan absorbed Taiwan. As a result of the Russo-Japanese War in 1905, Japan took part of Sakhalin Island from
Russia. Korea was annexed in 1910. During World War I, Japan took German-leased territories in China’s Shandong Province, as well as the Mariana, Caroline, and
Marshall Islands. In 1918, Japan occupied parts of far eastern Russia and parts of eastern Siberia as a participant in the Siberian Intervention. In 1931 Japan
conquered Manchuria from China. During the Second Sino-Japanese War in 1937, Japan's military invaded central China and by the end of the Pacific War, Japan had
conquered much of the Far East, including Hong Kong, Vietnam, Cambodia, Myanmar, the Philippines, Indonesia, part of New Guinea and some islands of the Pacific
Ocean. Japan also invaded Thailand, pressuring the country into a Thai/Japanese alliance. Its colonial ambitions were ended by the victory of the United States
in the Second World War and the following treaties which remanded those territories to American administration or their original owners.
</item 8>

<item 9>
Korean War
On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet
to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with
the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan
invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise
of the UN".
</item 9>

<item 10>
Korean War
In April 1950, Stalin gave Kim permission to invade the South under the condition that Mao would agree to send reinforcements if they became needed. Stalin made
it clear that Soviet forces would not openly engage in combat, to avoid a direct war with the Americans. Kim met with Mao in May 1950. Mao was concerned that
the Americans would intervene but agreed to support the North Korean invasion. China desperately needed the economic and military aid promised by the Soviets.
At that time, the Chinese were in the process of demobilizing half of the PLA's 5.6 million soldiers. However, Mao sent more ethnic Korean PLA veterans to Korea
and promised to move an army closer to the Korean border. Once Mao's commitment was secured, preparations for war accelerated.
</item 10>
=== END ITEM id=bb420066567b2728 ===
