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

This file has 3 items.

=== ITEM id=4f5caab66d0f91f2 ===
Gold sentences and facts:
Sentence 0: Erich Zakowski (born 25 November 1934 in East Prussia) is a German master mechanic, and the founder and longtime head of the Zakspeed racing team.
  Fact 0.0: Erich Zakowski was born on 25 November 1934.
  Fact 0.1: Erich Zakowski was born in East Prussia.
  Fact 0.2: Erich Zakowski is a German master mechanic.
  Fact 0.3: Erich Zakowski is the founder of the Zakspeed racing team.
  Fact 0.4: Erich Zakowski is the longtime head of the Zakspeed racing team.
Sentence 1: After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone, which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the orders of Leonid Brezhnev to make way for a new "House of the Soviets".
  Fact 1.0: After the expulsion of the German population, ethnic Russians, Belarusians, and Ukrainians were settled in the northern part.
  Fact 1.1: In the Soviet part of the region, a policy of eliminating all remnants of German history was pursued.
  Fact 1.2: All German place names in the Soviet part of the region were replaced by new Russian names.
  Fact 1.3: The exclave was a military zone.
  Fact 1.4: The exclave was closed to foreigners.
  Fact 1.5: Soviet citizens could only enter the exclave with special permission.
  Fact 1.6: In 1967 the remnants of Königsberg Castle were demolished on the orders of Leonid Brezhnev.
  Fact 1.7: The Königsberg Castle remnants were demolished to make way for a new "House of the Soviets".

Retrieved items:
<item 1>
Russian Far East
The Russian Far East (Russian: Дальний Восток России, tr. Dal'niy Vostok Rossii; IPA: (ˈdaljnjɪj vɐˈstok rɐˈsjiɪ)) is the Russian part of the Far East, i.e. the
extreme east parts of Russia, between Lake Baikal in Eastern Siberia and the Pacific Ocean. The Far Eastern Federal District, which covers this area, borders
with the Siberian Federal District to the west. The Far Eastern Federal District has land borders with the People's Republic of China and North Korea to the
south west and maritime borders with Japan and the United States. Although traditionally considered part of Siberia, the Russian Far East is categorized
separately from Siberia in Russian regional schemes (and previously during the Soviet era when it was called the Soviet Far East).
</item 1>

<item 2>
Rostov
Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake
Nero, northeast of Moscow. Population:
</item 2>

<item 3>
Sokolniki District
Sokolniki District () is a district of the Eastern Administrative Okrug of the federal city of Moscow located in the north-east corner of the city. Population:
</item 3>

<item 4>
Ulyanovsk Oblast
Ulyanovsk Oblast (Russian: Улья́новская о́бласть, Ulyanovskaya oblast) is a federal subject of Russia (an oblast). It is located in the Volga Federal District.
Its administrative center is the city of Ulyanovsk. Population: 1,292,799 (2010 Census).
</item 4>

<item 5>
Cielętnik
Cielętnik () is a village in the administrative district of Gmina Braniewo, within Braniewo County, Warmian-Masurian Voivodeship, in northern Poland, close to
the border with the Kaliningrad Oblast of Russia. It lies approximately west of Braniewo and north-west of the regional capital Olsztyn.
</item 5>

<item 6>
Vladimir-Suzdal
Vladimir-Suzdal (, "Vladimirsko-Suzdal'skaya"), also Vladimir-Suzdalian Rus' formally known as the Grand Duchy of Vladimir (1157–1331) (,
"Vladimiro-Suzdal'skoye knyazhestvo"; ), was one of the major principalities that succeeded Kievan Rus' in the late 12th century, centered in
Vladimir-on-Klyazma. With time the principality grew into a grand duchy divided into several smaller principalities. After being conquered by the Mongol Empire,
the principality became a self-governed state headed by its own nobility. A governorship of principality, however, was prescribed by a Khan declaration (jarlig)
issued from the Golden Horde to a noble family of any of smaller principalities.
</item 6>

<item 7>
Molotov–Ribbentrop Pact
The stated clauses of the Nazi-Soviet non-aggression pact were a guarantee of non-belligerence by each party towards the other, and a written commitment that
neither party would ally itself to, or aid, an enemy of the other party. In addition to stipulations of non-aggression, the treaty included a secret protocol
that divided territories of Romania, Poland, Lithuania, Latvia, Estonia, and Finland into German and Soviet "spheres of influence", anticipating potential
"territorial and political rearrangements" of these countries. Thereafter, Germany invaded Poland on 1 September 1939. After the Soviet–Japanese ceasefire
agreement took effect on 16 September, Stalin ordered his own invasion of Poland on 17 September. Part of southeastern (Karelia) and Salla region in Finland
were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania, and parts of Romania (Bessarabia,
Northern Bukovina, and the Hertza region). Concern about ethnic Ukrainians and Belarusians had been proffered as justification for the Soviet invasion of
Poland.
</item 7>

<item 8>
Reuss-Ebersdorf
Following the death of Count Heinrich X of Reuss-Lobenstein in 1671, Reuss-Lobenstein was ruled jointly by his three sons Heinrich III, Heinrich VIII and
Heinrich X. In 1678 Reuss-Lobenstein was partitioned with Heinrich III remaining Count of Reuss-Lobenstein, Heinrich VIII becoming Count of Reuss-Hirschberg and
Heinrich X becoming the Count of Reuss-Ebersdorf.
</item 8>

<item 9>
Świecie County
Świecie County () is a unit of territorial administration and local government (powiat) in Kuyavian-Pomeranian Voivodeship, north-central Poland. It came into
being on January 1, 1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Świecie, which lies
north of Toruń and north-east of Bydgoszcz. The only other town in the county is Nowe, lying north-east of Świecie.
</item 9>

<item 10>
Frédéric Chopin
In September 1828 Chopin, while still a student, visited Berlin with a family friend, zoologist Feliks Jarocki, enjoying operas directed by Gaspare Spontini and
attending concerts by Carl Friedrich Zelter, Felix Mendelssohn and other celebrities. On an 1829 return trip to Berlin, he was a guest of Prince Antoni
Radziwiłł, governor of the Grand Duchy of Posen—himself an accomplished composer and aspiring cellist. For the prince and his pianist daughter Wanda, he
composed his Introduction and Polonaise brillante in C major for cello and piano, Op. 3.
</item 10>

<item 11>
Wojkowo
Wojkowo () is a village in the administrative district of Gmina Bisztynek, within Bartoszyce County, Warmian-Masurian Voivodeship, in northern Poland. It lies
approximately north-east of Bisztynek, south-east of Bartoszyce, and north-east of the regional capital Olsztyn.
</item 11>

<item 12>
Szelment
Szelment is a settlement in the administrative district of Gmina Szypliszki, within Suwałki County, Podlaskie Voivodeship, in north-eastern Poland, close to the
border with Lithuania. Szelment is located 15 km north of Suwałki. It is also home to a 1000m cable car line, the second-longest in Poland. It is located 6.0 km
from the nearest city in Lithuania, Salaperaugis.
</item 12>

<item 13>
Kremlin, Wisconsin
Kremlin is an unincorporated community located in the town of Pembine, Marinette County, Wisconsin, United States. Kremlin is located on the Canadian National
Railway southeast of Niagara.
</item 13>

<item 14>
Schmidt Island
Schmidt Island () is one of the islands of the Severnaya Zemlya group in the Russian Arctic and was named after Soviet scientist and first head of the Chief
Directorate of the Northern Sea Route, Otto Schmidt. It is located at the far northwestern end of the archipelago and lies slightly south of the Arctic Cape on
Komsomolets Island.
</item 14>

<item 15>
Molotov–Ribbentrop Pact
Stalin's invasion of Bukovina in 1940 violated the pact, as it went beyond the Soviet sphere of influence agreed with the Axis.
</item 15>

<item 16>
Kołzin
Kołzin is a settlement in the administrative district of Gmina Sianów, within Koszalin County, West Pomeranian Voivodeship, in north-western Poland. It lies
approximately north of Sianów, north-east of Koszalin, and north-east of the regional capital Szczecin.
</item 16>

<item 17>
Szlachta
The sovereignty of szlachta was ended in 1795 by Partitions of Poland, and until 1918 their legal status was dependent on policies of the Russian Empire, the
Kingdom of Prussia or the Habsburg Monarchy.
</item 17>

<item 18>
Yaroslavl
Yaroslavl () is a city and the administrative center of Yaroslavl Oblast, Russia, located northeast of Moscow. The historic part of the city, a World Heritage
Site, is located at the confluence of the Volga and the Kotorosl Rivers. It is one of the Golden Ring cities, a group of historic cities northeast of Moscow
that have played an important role in Russian history. In 2010, the city had a population of 591,486.
</item 18>

<item 19>
Oboyansky District
Oboyansky District () is an administrative and municipal district (raion), one of the twenty-eight in Kursk Oblast, Russia. It is located in the south of the
oblast. The area of the district is . Its administrative center is the town of Oboyan. Population: 35,815 (2002 Census); The population of Oboyan accounts for
43.7% of the district's total population.
</item 19>

<item 20>
Snoma Finnish Cemetery
The Snoma Finnish Cemetery is a cemetery located about 3.5 miles southeast of Fruitdale, in Butte County, South Dakota, United States. In 1885, a small Finnish
community called Snoma was founded nearby, and the residents built the cemetery. It was added to the National Register of Historical Places on November 13,
1985.
</item 20>

<item 21>
Erik Neutsch
After 1960 Neutsch worked both as a journalist and as a writer of books.   In 1963 he became a member of the SED regional leadership team and in 1970/71 he
spent a year as a volunteer Political commissar with the National People's Army.
</item 21>

<item 22>
Slavs
Because of the vastness and diversity of the territory occupied by Slavic people, there were several centers of Slavic consolidation. In the 19th century,
Pan-Slavism developed as a movement among intellectuals, scholars, and poets, but it rarely influenced practical politics and did not find support in some
nations that had Slavic origins. Pan-Slavism became compromised when the Russian Empire started to use it as an ideology justifying its territorial conquests in
Central Europe as well as subjugation of other ethnic groups of Slavic origins such as Poles and Ukrainians, and the ideology became associated with Russian
imperialism. The common Slavic experience of communism combined with the repeated usage of the ideology by Soviet propaganda after World War II within the
Eastern bloc (Warsaw Pact) was a forced high-level political and economic hegemony of the USSR dominated by Russians. A notable political union of the 20th
century that covered most South Slavs was Yugoslavia, but it ultimately broke apart in the 1990s along with the Soviet Union.
</item 22>

<item 23>
Pierzchnianka
Pierzchnianka is a village in the administrative district of Gmina Pierzchnica, within Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It
lies approximately east of Pierzchnica and south-east of the regional capital Kielce.
</item 23>

<item 24>
1939 German ultimatum to Lithuania
In January 1928, after long and difficult negotiations, Germany and Lithuania signed a border treaty, which left Klaipėda on the Lithuanian side. However,
tensions began rising in the 1930s after the Weimar Republic was replaced with Nazi Germany. An especially tense period came in February 1934 when the
Lithuanian government arrested dozens of pro-Nazi activists. In response to these arrests and trials, Germany declared a boycott of Lithuanian agricultural
imports. The boycott caused an economic crisis in Suvalkija (southern Lithuania), where farmers organized violent protests. However, after the plebiscite in
Saar most of the pro-Nazi prisoners received amnesty. In the wake of the amnesties, Lithuanian prestige suffered both abroad and in Klaipėda, allowing Germany
to strengthen its influence in the region.
</item 24>

<item 25>
Molotov–Ribbentrop Pact
Of the territories of Poland annexed by the Soviet Union between 1939 and 1940, the region around Białystok and a minor part of Galicia east of the San river
around Przemyśl were returned to the Polish state at the end of World War II. Of all other territories annexed by the USSR in 1939–40, the ones detached from
Finland (Karelia, Petsamo), Estonia (Ingrian area and Petseri County) and Latvia (Abrene) remained part of the Russian Federation, the successor state of the
Soviet Union, after 1991. Northern Bukovina, Southern Bessarabia and Hertza remain part of Ukraine.
</item 25>

<item 26>
Wełdkówko
Wełdkówko (German: "Klein Voldekow") is a village in the administrative district of Gmina Tychowo, within Białogard County, West Pomeranian Voivodeship, in
north-western Poland. It lies approximately north-east of Tychowo, east of Białogard, and north-east of the regional capital Szczecin.
</item 26>

<item 27>
Heinrich Gross (rabbi)
Heinrich Gross, writing also as Henri Gross (born Szenicz, Hungarian Kingdom, now Senica, Slovakia, November 6, 1835; died 1910), was a German rabbi. He was a
pupil in rabbinical literature of Judah Aszod.
</item 27>

<item 28>
Skórnice
Skórnice is a village in the administrative district of Gmina Fałków, within Końskie County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately west of Fałków, west of Końskie, and north-west of the regional capital Kielce.
</item 28>

<item 29>
Suraż
Suraż, which has a long and rich history, and was a royal town in the Kingdom of Poland, currently is one of the smallest municipalities of the country, with a
population of only 1012 (as of June 30, 2012).
</item 29>

<item 30>
Sucha County
The county covers an area of . As of 2006 its total population is 82,045, out of which the population of Sucha Beskidzka is 9,726, that of Maków Podhalański is
5,738, that of Jordanów is 5,112, and the rural population is 61,469.
</item 30>

<item 31>
Chelyabinsk
Chelyabinsk () is a city and the administrative center of Chelyabinsk Oblast, Russia, located in the northeast of the oblast, south of Yekaterinburg, just to
the east of the Ural Mountains, on the Miass River, on the border of Europe and Asia. Population:
</item 31>

<item 32>
Andreas Zülow
Andreas Zülow (born 23 October 1965 in Ludwigslust) is a retired amateur boxer from East Germany who won a Lightweight gold medal at the 1988 Summer Olympic
Games. He also won the Silver medal at the 1989 World Amateur Boxing Championships in Moscow, and the Bronze medal at the 1986 World Amateur Boxing
Championships in Reno.
</item 32>

<item 33>
Bibice
Bibice is a village in the administrative district of Gmina Zielonki, within Kraków County, Lesser Poland Voivodeship, in southern Poland. It lies approximately
north of the regional capital Kraków.
</item 33>

<item 34>
Soviet Union in World War II
Germany invaded Poland on 1 September 1939. Joseph Stalin waited until 17 September before launching his own invasion of Poland. Part of southeastern (Karelia)
and the Salla region of Finland were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania,
and parts of Romania (Bessarabia, Northern Bukovina and the Hertza region). It was only in 1989 that the Soviet Union admitted the existence of the secret
protocol of the Nazi - Soviet pact regarding the planned divisions of these territories. The invasion of Bukovina violated the Molotov - Ribbentrop Pact, as it
went beyond the Soviet sphere agreed with the Axis.
</item 34>

<item 35>
Kaliningrad
Kaliningrad (Russian: Калининград, IPA: (kəljɪnjɪnˈɡrat); former German name: Königsberg; Yiddish: קעניגסבערג, Kenigsberg; Russian: Кёнигсберг, tr. Kyonigsberg;
Old Prussian: Twangste, Kunnegsgarbs, Knigsberg) is the administrative center of Kaliningrad Oblast, a Russian exclave between Poland and Lithuania on the
Baltic Sea.
</item 35>

<item 36>
Leninsk-Kuznetsky District
Leninsk-Kuznetsky District (, ) is an administrative district (raion), one of the nineteen in Kemerovo Oblast, Russia. As a municipal division, it is
incorporated as Leninsk-Kuznetsky Municipal District. It is located in the west of the oblast. The area of the district is . Its administrative center is the
city of Leninsk-Kuznetsky (which is not administratively a part of the district). Population: 27,825 (2002 Census);
</item 36>

<item 37>
Czarnogłowy
Czarnogłowy () is a village in the administrative district of Gmina Przybiernów, within Goleniów County, West Pomeranian Voivodeship, in north-western Poland.
It lies approximately east of Przybiernów, north of Goleniów, and north-east of the regional capital Szczecin.
</item 37>

<item 38>
Yosyf Zisels
He was a member of the Ukrainian Helsinki group (UHG), involved in the samizdat movement, human rights activist, prominent activist in the Jewish movement in
Ukraine, and a political prisoner.
</item 38>

<item 39>
Vyshnivets Palace
The Vyshnivets Palace () or the Wiśniowiecki Palace () is located in the urban-type settlement of Vyshnivets (near the city of Zbarazh) in Ternopil Oblast of
western Ukraine. Historically, it was the main seat of the Wiśniowiecki princely family which takes its name from this castle.
</item 39>

<item 40>
Bukovina
A region of Moldavia during the Middle Ages, the territory of what became known as Bukovina was, from 1774 to 1918, an administrative division of the Habsburg
Monarchy, the Austrian Empire, and Austria-Hungary. After World War I, Romania established its control over Bukovina. In 1940, the northern half of Bukovina was
annexed by the Soviet Union in violation of the Molotov–Ribbentrop Pact, and currently is part of Ukraine.
</item 40>

<item 41>
Zaranna
Zaranna is a village in the administrative district of Gmina Strzelce, within Kutno County, Łódź Voivodeship, in central Poland. It lies approximately north of
Kutno and north of the regional capital Łódź.
</item 41>

<item 42>
Dissolution of the Soviet Union
In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's
Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of
stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people
participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras
Shevchenko.
</item 42>

<item 43>
Kievan Rus'
Prior to the emergence of Kievan Rus' in the 9th century AD, the lands between the Baltic Sea and Black Sea were primarily populated by eastern Slavic tribes.
In the northern region around Novgorod were the Ilmen Slavs and neighboring Krivichi, who occupied territories surrounding the headwaters of the West Dvina,
Dnieper, and Volga Rivers. To their north, in the Ladoga and Karelia regions, were the Finnic Chud tribe. In the south, in the area around Kiev, were the
Poliane, a group of Slavicized tribes with Iranian origins, the Drevliane to the west of the Dnieper, and the Severiane to the east. To their north and east
were the Vyatichi, and to their south was forested land settled by Slav farmers, giving way to steppelands populated by nomadic herdsmen.
</item 43>

<item 44>
Zoltán Huszárik
Huszárik was born in the small village of Domony, Hungary. His father died when he was two years old. Being an only child, Huszárik had an adoring relationship
with his widowed mother. His background had a great influence on his work.
</item 44>

<item 45>
Irkutsky District
Irkutsky District () is an administrative district, one of the thirty-three in Irkutsk Oblast, Russia. Municipally, it is incorporated as Irkutsky Municipal
District. It is located in the south of the oblast. The area of the district is . Its administrative center is the city of Irkutsk (which is not
administratively a part of the district). As of the 2010 Census, the total population of the district was 84,322.
</item 45>

<item 46>
Gleiwitz incident
The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German
border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler
and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made
accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in
Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World
War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for
his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will
not be asked whether he told the truth".
</item 46>

<item 47>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 47>

<item 48>
Dialect
Today the boundaries of the Ukrainian language to the Russian language are still not drawn clearly, with an intermediate dialect between them, called Surzhyk,
developing in Ukraine.
</item 48>

<item 49>
Beryslav Raion
Beryslav Raion (, ) is one of the 18 administrative raions (a "district") of Kherson Oblast in southern Ukraine. Its administrative center is located in the
city of Beryslav. Its population was 55,976 as of the 2001 Ukrainian Census. Current population:
</item 49>

<item 50>
Wicimiczki
Wicimiczki () is a village in the administrative district of Gmina Płoty, within Gryfice County, West Pomeranian Voivodeship, in north-western Poland. It lies
approximately north-east of Płoty, south-east of Gryfice, and north-east of the regional capital Szczecin.
</item 50>

<item 51>
Pietraszki, Warmian-Masurian Voivodeship
Pietraszki () is a village in the administrative district of Gmina Gołdap within Gołdap County Warmian-Masurian Voivodeship, in northern Poland. Pietraszki lies
close to the border with the Kaliningrad Oblast of Russia. and is approximately west of Gołdap and northeast of the regional capital Olsztyn.
</item 51>

<item 52>
Ashkenazi Jews
In the generations after emigration from the west, Jewish communities in places like Poland, Russia, and Belarus enjoyed a comparatively stable socio-political
environment. A thriving publishing industry and the printing of hundreds of biblical commentaries precipitated the development of the Hasidic movement as well
as major Jewish academic centers. After two centuries of comparative tolerance in the new nations, massive westward emigration occurred in the 19th and 20th
centuries in response to pogroms in the east and the economic opportunities offered in other parts of the world. Ashkenazi Jews have made up the majority of the
American Jewish community since 1750.
</item 52>

<item 53>
Krzysztof Wiesiołowski
Krzysztof Wiesiołowski (died 1637) was a Polish nobleman, starost of Tykocin and Supraśl, Stolnik of Lithuania and Ciwun of Wilno before 1620, Court Marshal of
Lithuania from 1619, Krajczy of Lithuania from 1620, and Grand Marshal of Lithuania from 1635.
</item 53>

<item 54>
Warsaw
After World War II, under a Communist regime set up by the conquering Soviets, the "Bricks for Warsaw" campaign was initiated, and large prefabricated housing
projects were erected in Warsaw to address the housing shortage, along with other typical buildings of an Eastern Bloc city, such as the Palace of Culture and
Science, a gift from the Soviet Union. The city resumed its role as the capital of Poland and the country's centre of political and economic life. Many of the
historic streets, buildings, and churches were restored to their original form. In 1980, Warsaw's historic Old Town was inscribed onto UNESCO's World Heritage
list.
</item 54>

<item 55>
Krasnovishersky District
Krasnovishersky District () is an administrative district (raion) of Perm Krai, Russia; one of the thirty-three in the krai. Municipally, it is incorporated as
Krasnovishersky Municipal District. It is located in the northeast of the krai, in the valley of the Vishera River, and borders with the Komi Republic in the
north, Sverdlovsk Oblast in the east, Cherdynsky District in the west, Solikamsky District in the south, and with the territory of the town of krai significance
of Alexandrovsk in the southeast. The area of the district is . Its administrative center is the town of Krasnovishersk. Population: The population of
Krasnovishersk accounts for 71.4% of the district's total population.
</item 55>

<item 56>
East Prussia
Because the duchy was outside of the core Holy Roman Empire, the prince-electors of Brandenburg were able to proclaim themselves King of Prussia beginning in
1701. After the annexation of most of western Royal Prussia in the First Partition of the Polish-Lithuanian Commonwealth in 1772, eastern (ducal) Prussia was
connected by land with the rest of the Prussian state and was reorganized as a province the following year (1773). Between 1829 and 1878, the Province of East
Prussia was joined with West Prussia to form the Province of Prussia.
</item 56>

<item 57>
Molotov–Ribbentrop Pact
At the beginning of the 1930s, the Nazi Party's rise to power increased tensions between Germany and the Soviet Union along with other countries with ethnic
Slavs, who were considered "Untermenschen" (inferior) according to Nazi racial ideology. Moreover, the anti-Semitic Nazis associated ethnic Jews with both
communism and financial capitalism, both of which they opposed. Consequently, Nazi theory held that Slavs in the Soviet Union were being ruled by "Jewish
Bolshevik" masters. In 1934, Hitler himself had spoken of an inescapable battle against both Pan-Slavism and Neo-Slavism, the victory in which would lead to
"permanent mastery of the world", though he stated that they would "walk part of the road with the Russians, if that will help us." The resulting manifestation
of German anti-Bolshevism and an increase in Soviet foreign debts caused German–Soviet trade to dramatically decline.
</item 57>

<item 58>
Battle of Zenta
The Battle of Zenta or Battle of Senta, fought on 11 September 1697 just south of Zenta (Serbian: Senta; then part of the Ottoman Empire; today in Serbia), on
the east side of the Tisa river, was a major engagement in the Great Turkish War (1683–1699) and one of the most decisive defeats in Ottoman history. In a
surprise attack, Habsburg Imperial forces routed the Ottoman army which was crossing the river. At the cost of a few hundred losses, the Habsburg forces
inflicted thousands of casualties on the Ottomans, dispersed the remainder and captured the Ottoman treasure. As an immediate consequence, the Ottoman Empire
lost control over Banat, while in the long run, the Habsburg victory at Zenta was the last decisive step that forced the Ottoman Empire into the Treaty of
Karlowitz (1699), ending the Ottoman control of large parts of Central Europe.
</item 58>

<item 59>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 59>

<item 60>
Modern history
The Russian Civil War was a multi-party war that occurred within the former Russian Empire after the Russian provisional government collapsed and the Soviets
under the domination of the Bolshevik party assumed power, first in Petrograd (St. Petersburg) and then in other places. In the wake of the October Revolution,
the old Russian Imperial Army had been demobilized; the volunteer-based Red Guard was the Bolsheviks' main military force, augmented by an armed military
component of the Cheka, the Bolshevik state security apparatus. There was an instituted mandatory conscription of the rural peasantry into the Red Army.
Opposition of rural Russians to Red Army conscription units was overcome by taking hostages and shooting them when necessary in order to force compliance.
Former Tsarist officers were utilized as "military specialists" (voenspetsy), taking their families hostage in order to ensure loyalty. At the start of the war,
three-fourths of the Red Army officer corps was composed of former Tsarist officers. By its end, 83% of all Red Army divisional and corps commanders were
ex-Tsarist soldiers.
</item 60>

<item 61>
Zhukovsky District, Kaluga Oblast
Zhukovsky District () is an administrative and municipal district (raion), one of the twenty-four in Kaluga Oblast, Russia. It is located in the northeast of
the oblast. The area of the district is . Its administrative center is the town of Zhukov. Population: 46,180 (2002 Census); The population of Zhukov accounts
for 24.8% of the district's total population.
</item 61>

<item 62>
Zacuscă
Zacuscă () is a vegetable spread popular in Romania. Similar spreads are found in other countries throughout, or bordering, the Balkans.
</item 62>

<item 63>
Russian language
Until the 20th century, the language's spoken form was the language of only the upper noble classes and urban population, as Russian peasants from the
countryside continued to speak in their own dialects. By the mid-20th century, such dialects were forced out with the introduction of the compulsory education
system that was established by the Soviet government. Despite the formalization of Standard Russian, some nonstandard dialectal features (such as fricative [ɣ]
in Southern Russian dialects) are still observed in colloquial speech.
</item 63>

<item 64>
Kexholm County
Kexholm County (, ) was a county of the Swedish Empire from 1634 to 1721, when the southern part was ceded to the Russian Empire in the Treaty of Nystad. The
capital of the county was Kexholm (), which today is Priozersk.
</item 64>

<item 65>
Borcuchy
Borcuchy is a village in the administrative district of Gmina Bałtów, within Ostrowiec County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately north-west of Bałtów, north-east of Ostrowiec Świętokrzyski, and east of the regional capital Kielce.
</item 65>

<item 66>
Ulchsky District
Ulchsky District () is an administrative and municipal district (raion), one of the seventeen in Khabarovsk Krai, Russia. It is located in the east of the krai.
The area of the district is . Its administrative center is the rural locality (a "selo") of Bogorodskoye. Population: The population of Bogorodskoye accounts
for 20.8% of the district's total population.
</item 66>

<item 67>
Russian Soviet Federative Socialist Republic
On April 17, 1946, the Kaliningrad Oblast — the northern portion of the former German province of East Prussia—was annexed by the Soviet Union and made part of
the Russian SFSR.
</item 67>

<item 68>
Zilwaukee, Michigan
Zilwaukee is a city in Saginaw County in the U.S. state of Michigan. The 2010 Census places the population at 1,658. The city is adjacent to and was created
from Zilwaukee Township. It is the home of the Zilwaukee Bridge.
</item 68>

<item 69>
Dissolution of the Soviet Union
On September 30, 1989, thousands of Belorussians, denouncing local leaders, marched through Minsk to demand additional cleanup of the 1986 Chernobyl disaster
site in Ukraine. Up to 15,000 protesters wearing armbands bearing radioactivity symbols and carrying the banned red-and-white Belorussian national flag filed
through torrential rain in defiance of a ban by local authorities. Later, they gathered in the city center near the government's headquarters, where speakers
demanded resignation of Yefrem Sokolov, the republic's Communist Party leader, and called for the evacuation of half a million people from the contaminated
zones.
</item 69>

<item 70>
Thuringia
During the Middle Ages, Thuringia was situated at the border between Germanic and Slavic territories, marked by the Saale river. The Ostsiedlung movement led to
the assimilation of Slavic people between the 11th and the 13th century under German rule. The population growth increased during the 18th century and stayed
high until World War I, before it slowed within the 20th century and changed to a decline since 1990. Since the beginning of Urbanisation around 1840, the
Thuringian cities have higher growth rates resp. smaller rates of decline than rural areas (many villages lost half of their population since 1950, whereas the
biggest cities (Erfurt and Jena) keep growing).
</item 70>

<item 71>
Christian Ackermann
Christian Ackermann was born in Königsberg. He worked in Riga, Stockholm, and Gdańsk, before becoming active in Tallinn from about 1672 until his death in 1710.
In 1675, Ackermann moved to Tallinn and acquired his own workshop. He probably died either in 1710 or a short time later from plague.
</item 71>

<item 72>
Slavs
The first half of the 20th century in Russia and the Soviet Union was marked by a succession of wars, famines and other disasters, each accompanied by
large-scale population losses. Stephen J. Lee estimates that, by the end of World War II in 1945, the Russian population was about 90 million fewer than it
could have been otherwise.
</item 72>

<item 73>
Chukotkan languages
Chukotkan (Chukotian, Chukotic) is a dialect cluster that forms one branch of the Chukotko-Kamchatkan language family. It is spoken in two autonomous regions at
the extreme northeast of Russia, bounded on the east by the Pacific and on the north by the Arctic.
</item 73>

<item 74>
Andraž nad Polzelo
Andraž nad Polzelo () is a settlement in the Municipality of Polzela in Slovenia. It lies in the Ložnica Hills north of Polzela and south of Velenje. The area
is part of the traditional region of Styria. The municipality is now included in the Savinja Statistical Region.
</item 74>

<item 75>
Ukraine
Following the Invasion of Poland in September 1939, German and Soviet troops divided the territory of Poland. Thus, Eastern Galicia and Volhynia with their
Ukrainian population became part of Ukraine. For the first time in history, the nation was united.In 1940, the Soviets annexed Bessarabia and northern Bukovina.
The Ukrainian SSR incorporated the northern and southern districts of Bessarabia, northern Bukovina, and the Hertsa region. But it ceded the western part of the
Moldavian Autonomous Soviet Socialist Republic to the newly created Moldavian Soviet Socialist Republic. These territorial gains of the USSR were
internationally recognized by the Paris peace treaties of 1947.
</item 75>

<item 76>
European Russia
European Russia is the western part of Russia that is a part of Eastern Europe. With a population of 110 million people, European Russia has about 77% of
Russia's population, but covers less than 25% of Russia's territory. European Russia includes Moscow and Saint Petersburg, the two largest cities in Russia.
</item 76>

<item 77>
Slavs
Pomors are distinguished by the presence of Y Haplogroup N among them. Postulated to originate from southeast Asia, it is found at high rates in Uralic peoples.
Its presence in Pomors (called "Northern Russians" in the report) attests to the non-Slavic tribes (mixing with Finnic tribes of northern Eurasia). Autosomally,
Russians are generally similar to populations in central-eastern Europe but some northern Russians are intermediate to Finno-Ugric groups.
</item 77>

<item 78>
Kortelisy
Kortelisy is a village in Ukraine which was destroyed on September 23, 1942 by Germany during the Nazi invasion of the Soviet Union during World War II. Almost
the entire population of 2,892 people were killed.
</item 78>

<item 79>
Kievan Rus'
In the northeast, Slavs from the Kievan region colonized the territory that later would become the Grand Duchy of Moscow by subjugating and merging with the
Finnic tribes already occupying the area. The city of Rostov, the oldest centre of the northeast, was supplanted first by Suzdal and then by the city of
Vladimir, which become the capital of Vladimir-Suzdal'. The combined principality of Vladimir-Suzdal asserted itself as a major power in Kievan Rus' in the late
12th century. In 1169 Prince Andrey Bogolyubskiy of Vladimir-Suzdal sacked the city of Kiev and took over the title of the (Великий Князь/Velikiy Knyaz/Grand
Prince or Grand Duke) to Vladimir, this way claiming the primacy in Rus'. Prince Andrey then installed his younger brother, who ruled briefly in Kiev while
Andrey continued to rule his realm from Suzdal. In 1299, in the wake of the Mongol invasion, the metropolitan moved from Kiev to the city of Vladimir and
Vladimir-Suzdal.
</item 79>

<item 80>
Beszyce
Beszyce is a village in the administrative district of Gmina Koprzywnica, within Sandomierz County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately west of Koprzywnica, south-west of Sandomierz, and south-east of the regional capital Kielce.
</item 80>

<item 81>
Crimean War
For over 200 years, Russia had been expanding southwards across the sparsely populated "Wild Fields" toward the warm water ports of the Black Sea that did not
freeze over like the handful of other ports available in the north. The goal was to promote year-round trade and a year-round navy.:11 Pursuit of this goal
brought the emerging Russian state into conflict with the Ukrainian Cossacks and then with the Tatars of the Crimean Khanate and Circassians. When Russia
conquered these groups and gained possession of southern Ukraine, known as New Russia during Russian imperial times, the Ottoman Empire lost its buffer zone
against Russian expansion, and Russia and the Ottoman Empire fell into direct conflict. The conflict with the Ottoman Empire also presented a religious issue of
importance, as Russia saw itself as the protector of Orthodox Christians, many of whom lived under Ottoman control and were treated as second-class citizens.(ch
1)
</item 81>

<item 82>
Rodnowo
Rodnowo () is a village in the administrative district of Gmina Bartoszyce, within Bartoszyce County, Warmian-Masurian Voivodeship, in northern Poland, close to
the border with the Kaliningrad Oblast of Russia. It lies approximately west of Bartoszyce and north of the regional capital Olsztyn.
</item 82>

<item 83>
Federalism
The post-Imperial nature of Russian subdivision of government changed towards a generally autonomous model which began with the establishment of the USSR (of
which Russia was governed as part). It was liberalized in the aftermath of the Soviet Union, with the reforms under Boris Yeltsin preserving much of the Soviet
structure while applying increasingly liberal reforms to the governance of the constituent republics and subjects (while also coming into conflict with Chechen
secessionist rebels during the Chechen War). Some of the reforms under Yeltsin were scaled back by Vladimir Putin.
</item 83>

<item 84>
Widuchowa, West Pomeranian Voivodeship
Widuchowa () is a village in Gryfino County, West Pomeranian Voivodeship, in north-western Poland, close to the German border. It is the seat of the gmina
(administrative district) called Gmina Widuchowa. It lies approximately south-west of Gryfino and south of the regional capital Szczecin.
</item 84>

<item 85>
Archangelgorod Governorate
Archangelgorod Governorate (, "Arkhangelogorodskaya guberniya"), or the Government of Archangelgorod, was an administrative division (a "guberniya") of the
Tsardom of Russia and then the Russian Empire, which existed from 1708 until 1780. Its seat was in Archangel (modern Arkhangelsk). The governorate was located
in the north of the Russian Empire and bordered Siberia Governorate in the east, Kazan Governorate in the southeast, Moscow and Ingermanland Governorates in the
southwest, Sweden (later independent Finland) in the west, and Norway in north-west. In the north, the governorate was limited by the White and Barents Seas.
</item 85>

<item 86>
Nepeuskun, Wisconsin
Nepeuskun, sometimes called Nepeuskin is a town in Winnebago County, Wisconsin, United States. The population was 710 at the 2010 census. The unincorporated
communities of Koro and Rush Lake are located in the town.
</item 86>

<item 87>
Alexander Gerschenkron
Born in Odessa, then part of the Russian Empire, Gerschenkron fled the country during the Russian Civil War in 1920 to Austria, where he attended the University
of Vienna, earning a doctorate in 1928. After the Anschluss in 1938, he emigrated to the United States.
</item 87>

<item 88>
Szlachta
During the Partitions of Poland from 1772 to 1795, its members began to lose these legal privileges and social status. From that point until 1918, the legal
status of the nobility was essentially dependent upon the policies of the three partitioning powers: the Russian Empire, the Kingdom of Prussia, and the
Habsburg Monarchy. The legal privileges of the szlachta were legally abolished in the Second Polish Republic by the March Constitution of 1921.
</item 88>

<item 89>
Gregor von Helmersen
He was an author of numerous memoirs on the geology of Russia, especially on coal and other mineral deposits of the country; and he wrote also some explanations
to accompany separate sheets of the geological map of Russia.
</item 89>

<item 90>
Russian language
In the 20th century, Russian was mandatorily taught in the schools of the members of the old Warsaw Pact and in other countries that used to be satellites of
the USSR. In particular, these countries include Poland, Bulgaria, the Czech Republic, Slovakia, Hungary, Albania, former East Germany and Cuba. However,
younger generations are usually not fluent in it, because Russian is no longer mandatory in the school system. According to the Eurobarometer 2005 survey,
though, fluency in Russian remains fairly high (20–40%) in some countries, in particular those where the people speak a Slavic language and thereby have an edge
in learning Russian (namely, Poland, Czech Republic, Slovakia, and Bulgaria).
</item 90>

<item 91>
Northern Seven Years' War
Later that summer, the Russians invaded Memel with 75,000 troops. Memel had one of the strongest fortresses in Prussia. However, after five days of artillery
bombardment the Russian army was able to storm it. The Russians then used Memel as a base to invade East Prussia and defeated a smaller Prussian force in the
fiercely contested Battle of Gross-Jägersdorf on 30 August 1757. However, it was not yet able to take Königsberg and retreated soon afterward. Still, it was a
new threat to Prussia. Not only was Frederick forced to break off his invasion of Bohemia, he was now forced to withdraw further into Prussian-controlled
territory. His defeats on the battlefield brought still more opportunist nations into the war. Sweden declared war on Prussia and invaded Pomerania with 17,000
men. Sweden felt this small army was all that was needed to occupy Pomerania and felt the Swedish army would not need to engage with the Prussians because the
Prussians were occupied on so many other fronts.
</item 91>

<item 92>
Brzyska Wola
Brzyska Wola (, "Brys’ka Volia") is a village in the administrative district of Gmina Kuryłówka, within Leżajsk County, Subcarpathian Voivodeship, in
south-eastern Poland. It lies approximately north-east of Kuryłówka, north-east of Leżajsk, and north-east of the regional capital Rzeszów.
</item 92>

<item 93>
Battle of Gnila Lipa
The Battle of Gnila Lipa took place early in the World War I on 29–30 August 1914, when the Imperial Russian Army invaded Galicia and engaged the defending
Austro-Hungarian Army. It was part of a larger series of battles known collectively as the Battle of Galicia. The battle ended in a defeat of the
Austro-Hungarian forces.
</item 93>

<item 94>
Krasnolipie
Krasnolipie () is a village in the administrative district of Gmina Braniewo, within Braniewo County, Warmian-Masurian Voivodeship, in northern Poland, close to
the border with the Kaliningrad Oblast of Russia. It lies approximately east of Braniewo and north-west of the regional capital Olsztyn.
</item 94>

<item 95>
Krasnyi Mak
Krasny Mak (; ; ) is a selo in Bakhchysarai Raion of the Autonomous Republic of Crimea, a territory recognized by a majority of countries as part of Ukraine and
incorporated by Russia as the Republic of Crimea. It is located in the Crimean Mountains, southerly of Bakhchysarai. The village stretches along the Bystryanka
creek, a tributary of the river Belbek. Population:
</item 95>

<item 96>
Szlachta
By contrast, the nobilities of other European countries, except for Spain, amounted to a mere 1–3%, however the era of sovereign rules of Polish nobility ended
earlier than in other countries (excluding France) yet in 1795 (see: Partitions of Poland), since then their legitimation and future fate depended on
legislature and procedures of Russian Empire, Kingdom of Prussia or Habsburg Monarchy. Gradually their privileges were under further limitations to be
completely dissolved by March Constitution of Poland in 1921.
</item 96>

<item 97>
Adolf Rudnicki
Adolf Rudnicki, born Aron Hirschhorn (February 19, 1912, Warsaw − November 14, 1990, Warsaw) was a Polish author and essayist, best known for his works about
The Holocaust and the Jewish resistance in Poland during World War II.
</item 97>

<item 98>
Erich Zakowski
Erich Zakowski (born 25 November 1934 in East Prussia) is a German master mechanic, and the founder and longtime head of the Zakspeed racing team.
</item 98>

<item 99>
Erazmów
Erazmów is a village in the administrative district of Gmina Koluszki, within Łódź East County, Łódź Voivodeship, in central Poland. It lies approximately
north-east of Koluszki and east of the regional capital Łódź.
</item 99>

<item 100>
Edward G. Robinson
After one of his brothers was attacked by an anti-semitic mob, the family decided to immigrate to the United States. Robinson arrived in New York City on
February 21, 1904. "At Ellis Island I was born again", he wrote. "Life for me began when I was 10 years old." He grew up on the Lower East Side, had his Bar
Mitzvah at First Roumanian-American Congregation, and attended Townsend Harris High School and then the City College of New York, planning to become a criminal
attorney. An interest in acting and performing in front of people led to him winning an American Academy of Dramatic Arts scholarship, after which he changed
his name to "Edward G. Robinson" (the G. standing for his original surname).
</item 100>
=== END ITEM id=4f5caab66d0f91f2 ===

=== ITEM id=9d328ed7f6b89418 ===
Gold sentences and facts:
Sentence 0: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 0.0: In 1864, Atlanta became the target of a major Union invasion.
  Fact 0.1: Jeremy F. Gilmer feared in 1864 that Atlanta would become the target of a major Union invasion.
  Fact 0.2: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 0.3: The Battle of Peachtree Creek was fought in the area now covered by metropolitan Atlanta.
  Fact 0.4: The Battle of Atlanta was fought in the area now covered by metropolitan Atlanta.
  Fact 0.5: The Battle of Ezra Church was fought in the area now covered by metropolitan Atlanta.
  Fact 0.6: The Battle of Jonesboro was fought in the area now covered by metropolitan Atlanta.
  Fact 0.7: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 0.8: John Bell Hood's evacuation of Atlanta followed a five-week siege.
  Fact 0.9: The five-week siege of Atlanta was mounted by Union Gen. William Sherman.
  Fact 0.10: John Bell Hood ordered all public buildings and possible Confederate assets destroyed.
Sentence 1: "Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
  Fact 1.0: 'Dunn Dunn' was produced by Born Immaculate and DJ Pooh.
  Fact 1.1: 'Dunn Dunn' is the second single from Shawty Lo's debut solo album, 'Units in the City'.
  Fact 1.2: Part of Shawty Lo's third single, 'Foolish,' is played at the end of 'Dunn Dunn'.
  Fact 1.3: At the end of the 'Dunn Dunn' video, 'to be continued' is seen on the screen.
Sentence 2: After the Civil War, the federal government established the first system of medical care in the South, known as the Freedmen's Bureau. The government constructed 40 hospitals, employed over 120 physicians, and treated well over one million sick and dying former slaves. The hospitals were short lived, lasting from 1865 to 1870. Freedmen's Hospital in Washington, DC remained in operation until the late nineteenth century, when it became part of Howard University.
  Fact 2.0: After the Civil War, the federal government established the first system of medical care in the South.
  Fact 2.1: The first system of medical care in the South established by the federal government was known as the Freedmen's Bureau.
  Fact 2.2: The Freedmen's Bureau constructed 40 hospitals.
  Fact 2.3: The Freedmen's Bureau employed over 120 physicians.
  Fact 2.4: The Freedmen's Bureau treated well over one million sick and dying former slaves.
  Fact 2.5: The Freedmen's Bureau hospitals were short lived, lasting from 1865 to 1870.
  Fact 2.6: Freedmen's Hospital in Washington, DC remained in operation until the late nineteenth century.
  Fact 2.7: Freedmen's Hospital in Washington, DC became part of Howard University in the late nineteenth century.
Sentence 3: The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L. The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
  Fact 3.0: Shawty Lo is an American hip hop recording artist from Atlanta, Georgia.
  Fact 3.1: Shawty Lo has a discography.
  Fact 3.2: Shawty Lo embarked on his career with the Southern hip hop group D4L.
  Fact 3.3: Shawty Lo's discography consists of one studio album.
  Fact 3.4: Shawty Lo's discography consists of one posthumous album.
  Fact 3.5: Shawty Lo's discography consists of 15 mixtapes.
  Fact 3.6: Shawty Lo's discography consists of 20 singles.
  Fact 3.7: Shawty Lo's discography includes 12 singles as a featured artist.

Retrieved items:
<item 1>
Dunbar Hospital
The Dunbar Hospital was the first hospital for the black community in Detroit, Michigan. It is located at 580 Frederick Street, and is currently the
administrative headquarters of the Detroit Medical Society. It was listed on the National Register of Historic Places in 1979.
</item 1>

<item 2>
History of health care reform in the United States
After the Civil War, the federal government established the first system of medical care in the South, known as the Freedmen's Bureau. The government
constructed 40 hospitals, employed over 120 physicians, and treated well over one million sick and dying former slaves. The hospitals were short lived, lasting
from 1865 to 1870. Freedmen's Hospital in Washington, DC remained in operation until the late nineteenth century, when it became part of Howard University.
</item 2>

<item 3>
Col. Crawford Burn Site Monument
The Colonel Crawford Burn Site Monument is a war monument in rural Wyandot County, Ohio, United States. Placed in the 1870s, it commemorates the death by
burning of Colonel William Crawford during the concluding years of the American Revolution. The stone monument itself was long the subject of local interest,
and it has been named a historic site.
</item 3>

<item 4>
Parker F. Dunn
Parker F. Dunn (August 8, 1890 – October 23, 1918) was an American soldier serving in the United States Army during World War I who received the Medal of Honor
for bravery.
</item 4>

<item 5>
Gerold C. Dunn
Gerold Camarillo Dunn (July 11, 1911 – July 19, 1980) was an American attorney and jurist, who served as an Associate Justice of the California Court of Appeal
for the Second Appellate District in Division 4 from 1968 to 1977 and a Judge of the Los Angeles County Superior Court from 1967 to 1968. Dunn was appointed to
both posts by California Governor Ronald Reagan.
</item 5>

<item 6>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 6>

<item 7>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 7>

<item 8>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 8>

<item 9>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 9>

<item 10>
Spontaneous human combustion
In December 2010, the death of Michael Faherty in County Galway, Ireland, was recorded as ``spontaneous combustion ''by the coroner. The doctor, Ciaran
McLoughlin, made this statement at the inquiry into the death:`` This fire was thoroughly investigated and I'm left with the conclusion that this fits into the
category of spontaneous human combustion, for which there is no adequate explanation.''
</item 10>
=== END ITEM id=9d328ed7f6b89418 ===

=== ITEM id=37957699a22b79c1 ===
Gold sentences and facts:
Sentence 0: Alfred Kurella (May 2, 1895 – June 12, 1975) was a German author and functionary of the Socialist Unity Party of Germany (SED) in East Germany.
  Fact 0.0: Alfred Kurella was born on May 2, 1895.
  Fact 0.1: Alfred Kurella died on June 12, 1975.
  Fact 0.2: Alfred Kurella was a German author.
  Fact 0.3: Alfred Kurella was a functionary of the Socialist Unity Party of Germany (SED) in East Germany.
Sentence 1: Heinz-Josef Große was a 34-year-old East German (GDR) construction worker who was shot and killed on 29 March 1982 by GDR border guards on the Inner German border at Schifflersgrund, near Bad Sooden-Allendorf.
  Fact 1.0: Heinz-Josef Große was a 34-year-old East German (GDR) construction worker.
  Fact 1.1: Heinz-Josef Große was shot and killed on 29 March 1982.
  Fact 1.2: Heinz-Josef Große was shot and killed by GDR border guards on the Inner German border at Schifflersgrund, near Bad Sooden-Allendorf.
Sentence 2: East German literature is the literature produced in East Germany from the time of the Soviet occupation in 1945 until the end of the communist government in 1990. The literature of this period was heavily influenced by the concepts of socialist realism and controlled by the communist government. As a result, the literature of the German Democratic Republic (East Germany) was for decades dismissed as nothing more than "Boy meet Tractor literature", but its study is now considered a legitimate field. Because of its language, the literature is more accessible to western scholars and is considered to be one of the most reliable, if not the most reliable, sources about East Germany.
  Fact 2.0: East German literature is the literature produced in East Germany from the time of the Soviet occupation in 1945 until the end of the communist government in 1990.
  Fact 2.1: East German literature was heavily influenced by the concepts of socialist realism.
  Fact 2.2: East German literature was controlled by the communist government.
  Fact 2.3: East German literature was for decades dismissed as nothing more than "Boy meet Tractor literature".
  Fact 2.4: The study of East German literature is now considered a legitimate field.
  Fact 2.5: East German literature is more accessible to western scholars because of its language.
  Fact 2.6: East German literature is considered to be one of the most reliable, if not the most reliable, sources about East Germany.

Retrieved items:
<item 1>
ISO 3166-2:AL
ISO 3166-2:AL is the entry for Albania in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 1>

<item 2>
Burundi
Burundi (, ), officially the Republic of Burundi (, ; , or ), is a landlocked country amid the African Great Lakes region where East and Central Africa
converge. It is bordered by Rwanda to the north, Tanzania to the east and southeast, and the Democratic Republic of the Congo to the west; Lake Tanganyika lies
along its southwestern border. The capital is Gitega, having moved from Bujumbura in February 2019.
</item 2>

<item 3>
Kuthenkully
Kuthenkully or Kuthenkuli is a village in Tamil Nadu, India. It is in the Radhapuram taluk of Tirunelveli district. It gets its name from "kuthen" which means
the Hindu god Shiva who does "kazhi nadanam" or cosmic dance.
</item 3>

<item 4>
University of Kolwezi
The University of Kalemie (UNIKOL) is a public university in the Democratic Republic of the Congo, located in the province of Katanga, city of Kolwezi. At its
creation, it was an "Extension of the University of Lubumbashi", then called "University Centre of Kolwezi (C.U.K.)". Instruction is in French.
</item 4>

<item 5>
Kinyarwanda
Kinyarwanda (), known as Urufumbira in Kisoro, Uganda, is an official language of Rwanda and a dialect of the Rwanda-Rundi language spoken by at least 12
million people in Rwanda, Eastern Democratic Republic of the Congo and adjacent parts of southern Uganda (the mutually intelligible Kirundi dialect is the
official language of neighbouring Burundi). Kinyabwisha and Kinyamulenge are the mutually intelligible dialects spoken in North Kivu and South Kivu provinces of
neighbouring DR Congo.
</item 5>

<item 6>
Kalldrun
Kalldrun (also known as Kaldrun) is a settlement in the former Qendër municipality, Shkodër County, northern Albania. At the 2015 local government reform it
became part of the municipality Malësi e Madhe. It has a population of 554.
</item 6>

<item 7>
Kirtley, Kentucky
Kirtley is an unincorporated community in Ohio County, Kentucky, United States. Kirtley is located near the Green River in western Ohio County, west-northwest
of Centertown.
</item 7>

<item 8>
Kastrat (settlement)
Kastrat is a settlement in the former Kastrat Municipality, Shkodër County, northern Albania. At the 2015 local government reform it became part of the
municipality Malësi e Madhe. It has a population of 682.
</item 8>

<item 9>
Laurean Rugambwa
Laurean Rugambwa (July 12, 1912 – December 8, 1997) was the first modern native African Cardinal of the Roman Catholic Church. He served as Archbishop of Dar es
Salaam from 1968 to 1992, and was elevated to the cardinalate in 1960.
</item 9>

<item 10>
Alfred Kurella
Alfred Kurella (May 2, 1895 – June 12, 1975) was a German author and functionary of the Socialist Unity Party of Germany (SED) in East Germany.
</item 10>
=== END ITEM id=37957699a22b79c1 ===
