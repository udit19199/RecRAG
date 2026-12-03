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

This file has 2 items.

=== ITEM id=57ea8114340b3015 ===
Gold sentences and facts:
Sentence 0: The Code of Conduct and the Vietnam War is a report from an individual research project conducted by John McCain, Commander, United States Navy, at the National War College. It has a 44 pages and was released on April 8, 1974.
  Fact 0.0: The Code of Conduct and the Vietnam War is a report from an individual research project.
  Fact 0.1: The research project was conducted by John McCain, Commander, United States Navy, at the National War College.
  Fact 0.2: The report has 44 pages.
  Fact 0.3: The report was released on April 8, 1974.
Sentence 1: Kerry chaired the Senate Select Committee on POW/MIA Affairs from 1991 to 1993. The committee's report, which Kerry endorsed, stated there was "no compelling evidence that proves that any American remains alive in captivity in Southeast Asia." In 1994 the Senate passed a resolution, sponsored by Kerry and fellow Vietnam veteran John McCain, that called for an end to the existing trade embargo against Vietnam; it was intended to pave the way for normalization. In 1995, President Bill Clinton normalized diplomatic relations with the country of Vietnam.
  Fact 1.0: Kerry chaired the Senate Select Committee on POW/MIA Affairs from 1991 to 1993.
  Fact 1.1: The committee's report, which Kerry endorsed, stated there was "no compelling evidence that proves that any American remains alive in captivity in Southeast Asia."
  Fact 1.2: In 1994 the Senate passed a resolution sponsored by Kerry and fellow Vietnam veteran John McCain.
  Fact 1.3: The 1994 resolution called for an end to the existing trade embargo against Vietnam.
  Fact 1.4: The 1994 resolution was intended to pave the way for normalization.
  Fact 1.5: In 1995, President Bill Clinton normalized diplomatic relations with the country of Vietnam.

Retrieved items:
<item 1>
John Kerry
In his 2004 presidential campaign, Kerry criticized George W. Bush for the Iraq War. He and his running mate, North Carolina Senator John Edwards, lost the
election, finishing 35 electoral votes behind Bush and Vice President Dick Cheney. Kerry returned to the Senate, becoming Chairman of the Senate Committee on
Small Business and Entrepreneurship in 2007 and then of the Foreign Relations Committee in 2009. In January 2013, Kerry was nominated by President Barack Obama
to succeed outgoing Secretary of State Hillary Clinton and then confirmed by the U.S. Senate, assuming the office on February 1, 2013.
</item 1>

<item 2>
John Kerry
On April 22, 1971, Kerry appeared before a U.S. Senate committee hearing on proposals relating to ending the war. The day after this testimony, Kerry
participated in a demonstration with thousands of other veterans in which he and other Vietnam War veterans threw their medals and service ribbons over a fence
erected at the front steps of the United States Capitol building to dramatize their opposition to the war. Jack Smith, a Marine, read a statement explaining why
the veterans were returning their military awards to the government. For more than two hours, almost 1000 angry veterans tossed their medals, ribbons, hats,
jackets, and military papers over the fence. Each veteran gave his or her name, hometown, branch of service and a statement. Kerry threw some of his own
decorations and awards as well as some given to him by other veterans to throw. As Kerry threw his decorations over the fence, his statement was: "I'm not doing
this for any violent reasons, but for peace and justice, and to try and make this country wake up once and for all."
</item 2>

<item 3>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 3>

<item 4>
John Kerry
During the night of December 2 and early morning of December 3, 1968, Kerry was in charge of a small boat operating near a peninsula north of Cam Ranh Bay
together with a Swift boat (PCF-60). According to Kerry and the two crewmen who accompanied him that night, Patrick Runyon and William Zaladonis, they surprised
a group of Vietnamese men unloading sampans at a river crossing, who began running and failed to obey an order to stop. As the men fled, Kerry and his crew
opened fire on the sampans and destroyed them, then rapidly left. During this encounter, Kerry received a shrapnel wound in the left arm above the elbow. It was
for this injury that Kerry received his first Purple Heart Medal.
</item 4>

<item 5>
John Kerry
During his tour on the guided missile frigate USS Gridley, Kerry requested duty in South Vietnam, listing as his first preference a position as the commander of
a Fast Patrol Craft (PCF), also known as a "Swift boat." These 50-foot (15 m) boats have aluminum hulls and have little or no armor, but are heavily armed and
rely on speed. "I didn't really want to get involved in the war", Kerry said in a book of Vietnam reminiscences published in 1986. "When I signed up for the
swift boats, they had very little to do with the war. They were engaged in coastal patrolling and that's what I thought I was going to be doing." However, his
second choice of billet was on a river patrol boat, or "PBR", which at the time was serving a more dangerous duty on the rivers of Vietnam.
</item 5>

<item 6>
John Kerry
Kerry established a separate political action committee, Keeping America's Promise, which declared as its mandate "A Democratic Congress will restore
accountability to Washington and help change a disastrous course in Iraq", and raised money and channeled contributions to Democratic candidates in state and
federal races. Through Keeping America's Promise in 2005, Kerry raised over $5.5 million for other Democrats up and down the ballot. Through his campaign
account and his political action committee, the Kerry campaign operation generated more than $10 million for various party committees and 179 candidates for the
U.S. House, Senate, state and local offices in 42 states focusing on the midterm elections during the 2006 election cycle. "Cumulatively, John Kerry has done as
much if not more than any other individual senator", Hassan Nemazee, the national finance chairman of the DSCC said.
</item 6>

<item 7>
John Kerry
Kerry was born in Aurora, Colorado and attended boarding school in Massachusetts and New Hampshire. He graduated from Yale University class of 1966 with a
political science major. Kerry enlisted in the Naval Reserve in 1966, and during 1968–1969 served an abbreviated four-month tour of duty in South Vietnam as
officer-in-charge (OIC) of a Swift Boat. For that service, he was awarded combat medals that include the Silver Star Medal, Bronze Star Medal, and three Purple
Heart Medals. Securing an early return to the United States, Kerry joined the Vietnam Veterans Against the War organization in which he served as a nationally
recognized spokesman and as an outspoken opponent of the Vietnam War. He appeared in the Fulbright Hearings before the Senate Committee on Foreign Affairs where
he deemed United States war policy in Vietnam to be the cause of war crimes.
</item 7>

<item 8>
John Kerry
After returning to the United States, Kerry joined the Vietnam Veterans Against the War (VVAW). Then numbering about 20,000, VVAW was considered by some
(including the administration of President Richard Nixon) to be an effective, if controversial, component of the antiwar movement. Kerry participated in the
"Winter Soldier Investigation" conducted by VVAW of U.S. atrocities in Vietnam, and he appears in a film by that name that documents the investigation.
According to Nixon Secretary of Defense Melvin Laird, "I didn't approve of what he did, but I understood the protesters quite well", and he declined two
requests from the Navy to court martial Reserve Lieutenant Kerry over his antiwar activity.
</item 8>

<item 9>
APEC Vietnam 2006
APEC Vietnam 2006 was a series of political meetings held around Vietnam between the 21 member economies of the Asia-Pacific Economic Cooperation during 2006.
Various meetings were held across Vietnam in 2006. Leaders from all the member countries met from 18 to 19 November 2006 in Hanoi. Notable objectives that APEC
Vietnam 2006 aimed to achieve included advancing free trade and investments, enhancing human security and building stronger societies and a more dynamic and
harmonious community. The theme surrounding this APEC meeting was towards a dynamic community for sustainable development and prosperity.
</item 9>

<item 10>
John Kerry
Kerry chaired the Senate Select Committee on POW/MIA Affairs from 1991 to 1993. The committee's report, which Kerry endorsed, stated there was "no compelling
evidence that proves that any American remains alive in captivity in Southeast Asia." In 1994 the Senate passed a resolution, sponsored by Kerry and fellow
Vietnam veteran John McCain, that called for an end to the existing trade embargo against Vietnam; it was intended to pave the way for normalization. In 1995,
President Bill Clinton normalized diplomatic relations with the country of Vietnam.
</item 10>
=== END ITEM id=57ea8114340b3015 ===

=== ITEM id=bf938cee90ac7aec ===
Gold sentences and facts:
Sentence 0: Dmitry Borisovich (; 11 September 1253, Rostov – 1294, Rostov) was a Russian nobleman. He was the eldest of the three sons of Prince Rostov Boris Vasylkovych from his marriage to Princess Maria Yaroslavna of Murom. He was Prince of Rostov (1278–1286 and 1288–1294) and Prince of Uglich (1285–1288).
  Fact 0.0: Dmitry Borisovich was born on 11 September 1253 in Rostov.
  Fact 0.1: Dmitry Borisovich died in 1294 in Rostov.
  Fact 0.2: Dmitry Borisovich was a Russian nobleman.
  Fact 0.3: Dmitry Borisovich was the eldest of the three sons of Prince Rostov Boris Vasylkovych.
  Fact 0.4: Dmitry Borisovich's mother was Princess Maria Yaroslavna of Murom, whom Boris Vasylkovych married.
  Fact 0.5: Dmitry Borisovich was Prince of Rostov from 1278 to 1286 and from 1288 to 1294.
  Fact 0.6: Dmitry Borisovich was Prince of Uglich from 1285 to 1288.
Sentence 1: Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake Nero, northeast of Moscow. Population:
  Fact 1.0: Rostov is a town in Yaroslavl Oblast, Russia.
  Fact 1.1: Rostov is one of the oldest towns in Russia.
  Fact 1.2: Rostov is a tourist center of the Golden Ring.
  Fact 1.3: Rostov is located on the shores of Lake Nero.
  Fact 1.4: Rostov is located northeast of Moscow.

Retrieved items:
<item 1>
Battle of Sinop
The Battle of Sinop, or the Battle of Sinope, was a Russian naval victory over the Ottoman Empire during the Crimean War that took place on 30 November 1853 at
Sinop, a sea port in northern Anatolia, when a squadron of Imperial Russian warships struck and defeated a squadron of Ottoman ships anchored in the harbor. The
battle was a contributing factor to bringing France and Britain into the conflict. It is commemorated in Russia as a Day of Military Honour.
</item 1>

<item 2>
Vladimir-Suzdal
Vladimir-Suzdal (, "Vladimirsko-Suzdal'skaya"), also Vladimir-Suzdalian Rus' formally known as the Grand Duchy of Vladimir (1157–1331) (,
"Vladimiro-Suzdal'skoye knyazhestvo"; ), was one of the major principalities that succeeded Kievan Rus' in the late 12th century, centered in
Vladimir-on-Klyazma. With time the principality grew into a grand duchy divided into several smaller principalities. After being conquered by the Mongol Empire,
the principality became a self-governed state headed by its own nobility. A governorship of principality, however, was prescribed by a Khan declaration (jarlig)
issued from the Golden Horde to a noble family of any of smaller principalities.
</item 2>

<item 3>
Palace of the Soviets
The Palace of the Soviets (, "Dvorets Sovetov") was a project to construct an administrative center and a congress hall in Moscow, Russian SFSR, Soviet Union
(present-day Russian Federation) near the Kremlin, on the site of the demolished Cathedral of Christ the Saviour. The architectural contest for the Palace of
the Soviets (1931–1933) was won by Boris Iofan's neoclassical concept, subsequently revised by Iofan, Vladimir Shchuko and Vladimir Gelfreikh into a skyscraper.
If built, it would have become the world's tallest structure of its time. Construction started in 1937, and was terminated by the German invasion in 1941. In
1941–1942, its steel frame was disassembled for use in fortifications and bridges. Construction was never resumed. In 1958, the foundations of the Palace were
converted into what would become the world's largest open-air swimming pool, the Moskva Pool. The Cathedral was rebuilt in 1995–2000.
</item 3>

<item 4>
Oleg Lomakin
Oleg Leonidovich Lomakin (; August 29, 1924, Krasny Kholm, Tver Province, USSR – March 25, 2010, Saint Petersburg, Russian Federation) was a Russian Soviet
realist painter, Honored Artist of the RSFSR, who lived and worked in Saint Petersburg (former Leningrad). He was regarded as one of the major representatives
of the Leningrad school of painting.
</item 4>

<item 5>
Krasnovishersky District
Krasnovishersky District () is an administrative district (raion) of Perm Krai, Russia; one of the thirty-three in the krai. Municipally, it is incorporated as
Krasnovishersky Municipal District. It is located in the northeast of the krai, in the valley of the Vishera River, and borders with the Komi Republic in the
north, Sverdlovsk Oblast in the east, Cherdynsky District in the west, Solikamsky District in the south, and with the territory of the town of krai significance
of Alexandrovsk in the southeast. The area of the district is . Its administrative center is the town of Krasnovishersk. Population: The population of
Krasnovishersk accounts for 71.4% of the district's total population.
</item 5>

<item 6>
Dmitry Liss
Born in 1960, Dmitry Liss is a graduate of the Moscow Conservatory, where he studied with the Music Director of the Moscow Philharmonic Orchestra, Professor
Dmitry Kitayenko. Dmitry Liss began working with this orchestra as a conductor’s assistant. Upon graduation from the conservatory in 1984 he became a conductor
of the Kuzbass Symphony Orchestra. In 1991 he was appointed to the position of Chief Conductor of this orchestra and at this time became the youngest chief
conductor in Russia. Since 1995, Dmitry Liss has served as Artistic Director/Chief Conductor of the Ural Philharmonic Orchestra. Most recently, Liss was
appointed Associate Conductor of the Russian National Orchestra (1999). In 1997-1999 he was Principal Russian Conductor of the American Russian Youth Orchestra.
</item 6>

<item 7>
Molotov–Ribbentrop Pact
Of the territories of Poland annexed by the Soviet Union between 1939 and 1940, the region around Białystok and a minor part of Galicia east of the San river
around Przemyśl were returned to the Polish state at the end of World War II. Of all other territories annexed by the USSR in 1939–40, the ones detached from
Finland (Karelia, Petsamo), Estonia (Ingrian area and Petseri County) and Latvia (Abrene) remained part of the Russian Federation, the successor state of the
Soviet Union, after 1991. Northern Bukovina, Southern Bessarabia and Hertza remain part of Ukraine.
</item 7>

<item 8>
Donja Borina
Donja Borina () is a village in Serbia. It is situated in the Mali Zvornik municipality, in the Mačva District of Central Serbia. The village has a Serb ethnic
majority and its population was 1,731 in 2002.
</item 8>

<item 9>
Lebedyansky District
Lebedyansky District () is an administrative and municipal district (raion), one of the eighteen in Lipetsk Oblast, Russia. It is located in the northern
central part of the oblast. The area of the district is . Its administrative center is the town of Lebedyan. Population: 46,644 (2002 Census); The population of
Lebedyan accounts for 48.7% of the district's total population.
</item 9>

<item 10>
Federalism
The post-Imperial nature of Russian subdivision of government changed towards a generally autonomous model which began with the establishment of the USSR (of
which Russia was governed as part). It was liberalized in the aftermath of the Soviet Union, with the reforms under Boris Yeltsin preserving much of the Soviet
structure while applying increasingly liberal reforms to the governance of the constituent republics and subjects (while also coming into conflict with Chechen
secessionist rebels during the Chechen War). Some of the reforms under Yeltsin were scaled back by Vladimir Putin.
</item 10>

<item 11>
Natalia Morar
Natalia Morar (, ; born 12 January 1984 in Kotovsk, Moldavian SSR) is a Moldovan investigative journalist for the Russian magazine "New Times". She was a
permanent resident of Russia until she was expelled in December 2007, presumably for exposing corruption in Russia. Born in Moldova, she moved to Russia in 2002
to study sociology at the Moscow State University, which she graduated in 2007. Morar applied for Russian citizenship, which she was supposed to get in April
2008, but the citizenship was denied citing national security reasons.
</item 11>

<item 12>
Borcuchy
Borcuchy is a village in the administrative district of Gmina Bałtów, within Ostrowiec County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately north-west of Bałtów, north-east of Ostrowiec Świętokrzyski, and east of the regional capital Kielce.
</item 12>

<item 13>
Zhukovsky District, Kaluga Oblast
Zhukovsky District () is an administrative and municipal district (raion), one of the twenty-four in Kaluga Oblast, Russia. It is located in the northeast of
the oblast. The area of the district is . Its administrative center is the town of Zhukov. Population: 46,180 (2002 Census); The population of Zhukov accounts
for 24.8% of the district's total population.
</item 13>

<item 14>
Dissolution of the Soviet Union
In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's
Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of
stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people
participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras
Shevchenko.
</item 14>

<item 15>
Russian Synodal Bible
The Russian Synodal Bible (Russian: Синодальный перевод, The Synodal Translation) is a Russian non-Church Slavonic translation of the Bible commonly used by the
Russian Orthodox Church, Russian Baptists and other Protestant as well as Roman Catholic communities in Russia.
</item 15>

<item 16>
Russian Far East
The Russian Far East (Russian: Дальний Восток России, tr. Dal'niy Vostok Rossii; IPA: (ˈdaljnjɪj vɐˈstok rɐˈsjiɪ)) is the Russian part of the Far East, i.e. the
extreme east parts of Russia, between Lake Baikal in Eastern Siberia and the Pacific Ocean. The Far Eastern Federal District, which covers this area, borders
with the Siberian Federal District to the west. The Far Eastern Federal District has land borders with the People's Republic of China and North Korea to the
south west and maritime borders with Japan and the United States. Although traditionally considered part of Siberia, the Russian Far East is categorized
separately from Siberia in Russian regional schemes (and previously during the Soviet era when it was called the Soviet Far East).
</item 16>

<item 17>
Kievan Rus'
Prior to the emergence of Kievan Rus' in the 9th century AD, the lands between the Baltic Sea and Black Sea were primarily populated by eastern Slavic tribes.
In the northern region around Novgorod were the Ilmen Slavs and neighboring Krivichi, who occupied territories surrounding the headwaters of the West Dvina,
Dnieper, and Volga Rivers. To their north, in the Ladoga and Karelia regions, were the Finnic Chud tribe. In the south, in the area around Kiev, were the
Poliane, a group of Slavicized tribes with Iranian origins, the Drevliane to the west of the Dnieper, and the Severiane to the east. To their north and east
were the Vyatichi, and to their south was forested land settled by Slav farmers, giving way to steppelands populated by nomadic herdsmen.
</item 17>

<item 18>
Sochi railway station
Sochi railway station () () is the largest of the four railway stations in Sochi, and one of the largest railway stations in Krasnodar Krai. It is part of North
Caucasus Railway and located in the Tsentralny City District of Sochi.
</item 18>

<item 19>
Olga Kuragina
She competed for the USSR in the 1980 Summer Olympics held in Moscow, in the Pentathlon where she won the bronze medal behind team mates Nadezhda Tkachenko and
Olga Rukavishnikova for a Soviet clean sweep in the last Olympic pentathlon competition, after 1980 the women competed in the heptathlon event instead.
</item 19>

<item 20>
Tashtagolsky District
Tashtagolsky District () is an administrative district (raion), one of the nineteen in Kemerovo Oblast, Russia. As a municipal division, it is incorporated as
Tashtagolsky Municipal District. It is located in the south of the oblast. The area of the district is . Its administrative center is the town of Tashtagol
(which is not administratively a part of the district). Population: 34,545 (2002 Census);
</item 20>

<item 21>
Kochyovsky District
Kochyovsky District () is an administrative district (raion) of Komi-Permyak Okrug of Perm Krai, Russia; one of the thirty-three in the krai. Municipally, it is
incorporated as Kochyovsky Municipal District. It is located in the northwest of the krai. The area of the district is . Its administrative center is the rural
locality (a "selo") of Kochyovo. Population: The population of Kochyovo accounts for 31.4% of the district's total population.
</item 21>

<item 22>
Russia
Judiciary: The Constitutional Court, Supreme Court and lower federal courts, whose judges are appointed by the Federation Council on the recommendation of the
President, interpret laws and can overturn laws they deem unconstitutional.The president is elected by popular vote for a six-year term (eligible for a second
term, but not for a third consecutive term). Ministries of the government are composed of the Premier and his deputies, ministers, and selected other
individuals; all are appointed by the President on the recommendation of the Prime Minister (whereas the appointment of the latter requires the consent of the
State Duma). Leading political parties in Russia include United Russia, the Communist Party, the Liberal Democratic Party, and A Just Russia. In 2017, Russia
was ranked as 135th of 167 countries in the Democracy Index, compiled by The Economist Intelligence Unit, while the World Justice Project, as of 2014, ranked
Russia 80th of 99 countries surveyed in terms of rule of law.
</item 22>

<item 23>
Tsibritsa
The Tsibritsa (, pronounced ; also transliterated as "Cibrica", "Tzibritza"; ) is a river in the western Danubian Plain of northern Bulgaria and a right
tributary of the Danube. The river originates in the Shiroka Planina ("Wide Mountain") area of the Fore-Balkan Mountains near the Serbian border and flows in a
northeast direction diagonally through Montana Province. East of the village of Dolni Tsibar in Valchedram municipality, it flows into the Danube.
</item 23>

<item 24>
European Russia
European Russia is the western part of Russia that is a part of Eastern Europe. With a population of 110 million people, European Russia has about 77% of
Russia's population, but covers less than 25% of Russia's territory. European Russia includes Moscow and Saint Petersburg, the two largest cities in Russia.
</item 24>

<item 25>
Tolyatti
The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing
location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving
secretary of the Italian Communist Party).
</item 25>

<item 26>
Yuri Chesnokov (volleyball)
Yuri Borisovich Chesnokov (; January 22, 1933 – May 30, 2010) was a Russian volleyball player who competed for the Soviet Union in the 1964 Summer Olympics. He
was born in Moscow.
</item 26>

<item 27>
Slavyansky District
Slavyansky District () is an administrative district (raion), one of the thirty-eight in Krasnodar Krai, Russia. As a municipal division, it is incorporated as
Slavyansky Municipal District. It is located in the west of the krai. The area of the district is . Its administrative center is the town of Slavyansk-na-Kubani
(which is not administratively a part of the district). Population:
</item 27>

<item 28>
Irkutsky District
Irkutsky District () is an administrative district, one of the thirty-three in Irkutsk Oblast, Russia. Municipally, it is incorporated as Irkutsky Municipal
District. It is located in the south of the oblast. The area of the district is . Its administrative center is the city of Irkutsk (which is not
administratively a part of the district). As of the 2010 Census, the total population of the district was 84,322.
</item 28>

<item 29>
Ulitsa Akademika Korolyova
Ulitsa Akademika Korolyova (, ) is a station of the Moscow Monorail. It is located in the Ostankino District of the North-Eastern Administrative Okrug of
Moscow.
</item 29>

<item 30>
Visherka River
Visherka River () is a river in Perm Krai, Russia, a right tributary of the Kolva River. It is long, and its drainage basin covers . It flows out of lake
Chusovskoe in the north of the Cherdynsky District near its border with the Komi Republic. Its mouth is upstream of the uninhabited village of Bogatyryovo, from
the mouth of the Kolva River. Its most significant tributaries are:
</item 30>

<item 31>
Vadim Spiridonov
Vadim Semyonovich Spiridonov (; 14 October 1944 – 7 December 1989) was a Soviet film actor, film director. Honored Artist of the RSFSR (1984). Winner of the
State Prize of the USSR (1979), Winner of the Lenin Komsomol Prize (1980).
</item 31>

<item 32>
Lyuberetsky District
Lyuberetsky District () is an administrative and municipal district (raion), one of the thirty-six in Moscow Oblast, Russia. It is located in the central part
of the oblast east of the federal city of Moscow. The area of the district is . Its administrative center is the city of Lyubertsy. Population: 265,113 (2010
Census); The population of Lyubertsy accounts for 65.1% of the district's total population.
</item 32>

<item 33>
Dissolution of the Soviet Union
This liberalization, however, fostered nationalist movements and ethnic disputes within the Soviet Union. It also led indirectly to the revolutions of 1989, in
which Soviet-imposed communist regimes of the Warsaw Pact were peacefully toppled (Romania excepted), which in turn increased pressure on Gorbachev to introduce
greater democracy and autonomy for the Soviet Union's constituent republics. Under Gorbachev's leadership, the Communist Party of the Soviet Union in 1989
introduced limited competitive elections to a new central legislature, the Congress of People's Deputies (although the ban on other political parties was not
lifted until 1990).
</item 33>

<item 34>
Moscow
Moscow is situated on the Moskva River in the Central Federal District of European Russia, making it Europe's most populated inland city. The city is well known
for its architecture, particularly its historic buildings such as Saint Basil's Cathedral with its brightly coloured domes. With over 40 percent of its
territory covered by greenery, it is one of the greenest capitals and major cities in Europe and the world, having the largest forest in an urban area within
its borders -- more than any other major city -- even before its expansion in 2012. The city has served as the capital of a progression of states, from the
medieval Grand Duchy of Moscow and the subsequent Tsardom of Russia to the Russian Empire to the Soviet Union and the contemporary Russian Federation.
</item 34>

<item 35>
Slavs
The first half of the 20th century in Russia and the Soviet Union was marked by a succession of wars, famines and other disasters, each accompanied by
large-scale population losses. Stephen J. Lee estimates that, by the end of World War II in 1945, the Russian population was about 90 million fewer than it
could have been otherwise.
</item 35>

<item 36>
Kremlin, Wisconsin
Kremlin is an unincorporated community located in the town of Pembine, Marinette County, Wisconsin, United States. Kremlin is located on the Canadian National
Railway southeast of Niagara.
</item 36>

<item 37>
2017 FIFA Confederations Cup
Russia was announced as the hosts on 2 December 2010 after the country was awarded the hosting rights of the 2018 FIFA World Cup. The matches were played in
four different stadiums across four cities: Saint Petersburg, Moscow, Kazan, and Sochi. It was the first time Russia has hosted the tournament, and the third
time the Confederations Cup has been held in the European continent. As hosts, Russia qualified automatically for the tournament; they were joined by the six
winners of the FIFA confederation championships and the 2014 FIFA World Cup champions, Germany.
</item 37>

<item 38>
Chelyabinsk
Chelyabinsk () is a city and the administrative center of Chelyabinsk Oblast, Russia, located in the northeast of the oblast, south of Yekaterinburg, just to
the east of the Ural Mountains, on the Miass River, on the border of Europe and Asia. Population:
</item 38>

<item 39>
Rostov
Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake
Nero, northeast of Moscow. Population:
</item 39>

<item 40>
Kievan Rus'
In the northeast, Slavs from the Kievan region colonized the territory that later would become the Grand Duchy of Moscow by subjugating and merging with the
Finnic tribes already occupying the area. The city of Rostov, the oldest centre of the northeast, was supplanted first by Suzdal and then by the city of
Vladimir, which become the capital of Vladimir-Suzdal'. The combined principality of Vladimir-Suzdal asserted itself as a major power in Kievan Rus' in the late
12th century. In 1169 Prince Andrey Bogolyubskiy of Vladimir-Suzdal sacked the city of Kiev and took over the title of the (Великий Князь/Velikiy Knyaz/Grand
Prince or Grand Duke) to Vladimir, this way claiming the primacy in Rus'. Prince Andrey then installed his younger brother, who ruled briefly in Kiev while
Andrey continued to rule his realm from Suzdal. In 1299, in the wake of the Mongol invasion, the metropolitan moved from Kiev to the city of Vladimir and
Vladimir-Suzdal.
</item 40>

<item 41>
Nikita Belykh
Nikita Belykh was born on June 13, 1975. He graduated from Perm State University. In 1998 he became vice president of the Perm Financial-Industrial Group. In
2001 Belykh was first elected to the Legislative Assembly of the Perm Oblast, where he became chairman of the committee on economic policy and taxation.
</item 41>

<item 42>
Ulchsky District
Ulchsky District () is an administrative and municipal district (raion), one of the seventeen in Khabarovsk Krai, Russia. It is located in the east of the krai.
The area of the district is . Its administrative center is the rural locality (a "selo") of Bogorodskoye. Population: The population of Bogorodskoye accounts
for 20.8% of the district's total population.
</item 42>

<item 43>
Minsk Region
Minsk Region or Minsk Voblasć or Minsk Oblast (, "Minskaja vobłasć" ; , "Minskaja oblastj") is one of the regions of Belarus. Its administrative center is
Minsk, although it is a separate administrative territorial entity of Belarus. As of 2011, the region's population is 1,411,500.
</item 43>

<item 44>
Sokolniki District
Sokolniki District () is a district of the Eastern Administrative Okrug of the federal city of Moscow located in the north-east corner of the city. Population:
</item 44>

<item 45>
Kaliningrad
Kaliningrad (Russian: Калининград, IPA: (kəljɪnjɪnˈɡrat); former German name: Königsberg; Yiddish: קעניגסבערג, Kenigsberg; Russian: Кёнигсберг, tr. Kyonigsberg;
Old Prussian: Twangste, Kunnegsgarbs, Knigsberg) is the administrative center of Kaliningrad Oblast, a Russian exclave between Poland and Lithuania on the
Baltic Sea.
</item 45>

<item 46>
Beryslav Raion
Beryslav Raion (, ) is one of the 18 administrative raions (a "district") of Kherson Oblast in southern Ukraine. Its administrative center is located in the
city of Beryslav. Its population was 55,976 as of the 2001 Ukrainian Census. Current population:
</item 46>

<item 47>
Oleg Petrovich Orlov
Oleg Petrovich Orlov (born April 4, 1953 in Moscow) is a biologist, participator in post-soviet human rights movements in Russia, chairman of the Board of Human
Rights Center “Memorial,” executive board member of the Center's International, Historic-Educational Society. From 2004-2006 was in the President of the Russian
Federation's council for the development of civil society and human rights institutions. Laureate of the “For Freedom of Thought” award, given in honor of
Andrei Sakharov (2009). Member of the federal political council movement “Solidarity.”
</item 47>

<item 48>
Kaributas
Kaributas was born some time after 1350 (exact date is unknown) to Algirdas of Lithuania and Uliana of Tver. Born a pagan, around 1380 he was baptised in the
Orthodox rite and became the prince of Severian Novgorod. He adopted the Christian name of Dmitry and hence is sometimes referred to as Dmitry Korybut (a
combination of his Slavicised Lithuanian name Kaributas and his Christian name). He appeared in politics during the Lithuanian Civil War (1381–1384) when he
supported his brother Jogaila against his uncle Kęstutis and cousin Vytautas. In 1382 he began a rebellion in Severian Novgorod, engaging Kęstutis' forces so
that Jogaila could attack and capture lightly guarded Vilnius, capital of the Grand Duchy. He also witnessed the Treaty of Dubysa with the Teutonic Knights.
</item 48>

<item 49>
Dobjoi
Dobjoi is a village in the Tibet Autonomous Region of China north east of Shigatse. It lies at an altitude of 4,410 metres (14,471 feet).
</item 49>

<item 50>
Dmitri N. Smirnov (footballer)
Dmitri Nikolayevich Smirnov (; born 9 November 1980 in Moscow) is a Russian footballer. He is not related to Dmitry Alexandrovich Smirnov with whom he played on
the same team for several years for FC Torpedo-ZIL Moscow, Luch and Tom. To avoid confusion, he is usually referred to as Dmitri N. Smirnov.
</item 50>

<item 51>
Russian language
Russian (ру́сский язы́к, russkiy yazyk, pronounced [ˈruskʲɪj jɪˈzɨk] ( listen)) is an East Slavic language and an official language in Russia, Belarus,
Kazakhstan, Kyrgyzstan and many minor or unrecognised territories. It is an unofficial but widely-spoken language in Ukraine, Latvia, Estonia, and to a lesser
extent, the other countries that were once constituent republics of the Soviet Union and former participants of the Eastern Bloc. Russian belongs to the family
of Indo-European languages and is one of the three living members of the East Slavic languages. Written examples of Old East Slavonic are attested from the 10th
century onwards.
</item 51>

<item 52>
Russian Soviet Federative Socialist Republic
The Russian SFSR was controlled by the Communist Party of the Soviet Union, until the abortive 1991 August coup, which prompted President Yeltsin to suspend the
recently created Communist Party of the Russian Soviet Federative Socialist Republic.
</item 52>

<item 53>
Russian language
In the 20th century, Russian was mandatorily taught in the schools of the members of the old Warsaw Pact and in other countries that used to be satellites of
the USSR. In particular, these countries include Poland, Bulgaria, the Czech Republic, Slovakia, Hungary, Albania, former East Germany and Cuba. However,
younger generations are usually not fluent in it, because Russian is no longer mandatory in the school system. According to the Eurobarometer 2005 survey,
though, fluency in Russian remains fairly high (20–40%) in some countries, in particular those where the people speak a Slavic language and thereby have an edge
in learning Russian (namely, Poland, Czech Republic, Slovakia, and Bulgaria).
</item 53>

<item 54>
2017 FIFA Confederations Cup
Russia was announced as the host on 2 December 2010 after the country was awarded the hosting rights of the 2018 FIFA World Cup. The matches were played in four
different stadiums across four cities: Saint Petersburg, Moscow, Kazan, and Sochi. It was the first time Russia has hosted the tournament, and the third time
the Confederations Cup has been held in the European continent. As hosts, Russia qualified automatically for the tournament; they were joined by the six winners
of the FIFA confederation championships and the 2014 FIFA World Cup champions, Germany.
</item 54>

<item 55>
Victor Denisov
Victor L. Denisov (Victor Leonovich Denisov) (17 January 1944, Moscow, USSR) – a Russian playwright. The author of 33 plays. Known for depicting reality in
forms and displays that are not typical to the Russian theater. A member of the Moscow Writers Union (1995) and of the Theater Workers Union of the Russian
Federation. A specialist in American 20th century drama. A translator of more than 20 plays from English, as well as of novels, novellas, short stories and
essays. Ph.D. in philology (1982).
</item 55>

<item 56>
Dialect
Today the boundaries of the Ukrainian language to the Russian language are still not drawn clearly, with an intermediate dialect between them, called Surzhyk,
developing in Ukraine.
</item 56>

<item 57>
Schmidt Island
Schmidt Island () is one of the islands of the Severnaya Zemlya group in the Russian Arctic and was named after Soviet scientist and first head of the Chief
Directorate of the Northern Sea Route, Otto Schmidt. It is located at the far northwestern end of the archipelago and lies slightly south of the Arctic Cape on
Komsomolets Island.
</item 57>

<item 58>
Ravil Aryapov
Ravil Velimukhamedovich Aryapov (; born February 1, 1948 in Stavropol, now Tolyatti) is a Russian professional football coach and a former player. As of July
2009, he is an assistant coach with the reserve team of FC Krylia Sovetov Samara.
</item 58>

<item 59>
Oboyansky District
Oboyansky District () is an administrative and municipal district (raion), one of the twenty-eight in Kursk Oblast, Russia. It is located in the south of the
oblast. The area of the district is . Its administrative center is the town of Oboyan. Population: 35,815 (2002 Census); The population of Oboyan accounts for
43.7% of the district's total population.
</item 59>

<item 60>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 60>

<item 61>
Leonid Brezhnev
Leonid Ilyich Brezhnev (; Russian: Леони́д Ильи́ч Бре́жнев, IPA: [lʲɪɐˈnʲid ɪˈlʲjidʑ ˈbrʲeʐnʲɪf] (listen); Ukrainian: Леоні́д Іллі́ч Бре́жнєв, 19 December 1906
(O.S. 6 December) – 10 November 1982) was a Soviet politician. The fifth leader of the Soviet Union, he was General Secretary of the Central Committee of the
governing Communist Party of the Soviet Union (CPSU) from 1964 until his death in 1982. Ideologically, he was a Marxist-Leninist. He presided over the Soviet
Union's greatest involvement in world affairs, including détente with the West. But he also increasingly confronted the Sino-Soviet split, which divided and
weakened communist parties across the world.
</item 61>

<item 62>
Bering Sea
The Bering Sea is separated from the Gulf of Alaska by the Alaska Peninsula. It covers over and is bordered on the east and northeast by Alaska, on the west by
Russian Far East and the Kamchatka Peninsula, on the south by the Alaska Peninsula and the Aleutian Islands and on the far north by the Bering Strait, which
connects the Bering Sea to the Arctic Ocean's Chukchi Sea. Bristol Bay is the portion of the Bering Sea which separates the Alaska Peninsula from mainland
Alaska. The Bering Sea is named for Vitus Bering, a Danish navigator in Russian service, who in 1728 was the first European to systematically explore it,
sailing from the Pacific Ocean northward to the Arctic Ocean.
</item 62>

<item 63>
Ural Rakhimov
Ural Murtazovich Rakhimov (; , "Räximov Ural Mortaza ulı") (born December 13, 1961) is a Russian businessman of Bashkir ethnicity. Rakhimov is the 191st richest
man in Russia with a net worth of US$500 million as of 2011.
</item 63>

<item 64>
Bolshaya Lyampa
Bolshaya Lyampa () is a river in Perm Krai, Russia, a right tributary of Uls River which in turn is a tributary of Vishera River. The river is long. Its source
is near the border with Sverdlovsk Oblast. It flows into the Uls River from the larger river's mouth. The Bolshaya Lyampa's main tributary is the Malaya Lyampa
River.
</item 64>

<item 65>
Mark Fradkin
Mark Grigoryevich Fradkin (Марк Григорьевич Фрадкин, May 4, 1914 in Vitebsk, Russian Empire, now Belarus – April 4, 1990 in Moscow, USSR) was a Soviet composer,
author of numerous popular songs (many of which were co-written with poet Yevgeny Dolmatovsky) and musical scores for forty films. In 1979, Mark Fradkin
received the USSR State Prize and, in 1985, he was granted the status of the People’s Artist of the USSR.
</item 65>

<item 66>
Dmitry Borisovich
Dmitry Borisovich (; 11 September 1253, Rostov – 1294, Rostov) was a Russian nobleman. He was the eldest of the three sons of Prince Rostov Boris Vasylkovych
from his marriage to Princess Maria Yaroslavna of Murom. He was Prince of Rostov (1278–1286 and 1288–1294) and Prince of Uglich (1285–1288).
</item 66>

<item 67>
Novgorod Governorate
Novgorod Governorate (, "Novgorodskaya guberniya", Government of Novgorod), was an administrative division (a "guberniya") of the Russian Empire and the Russian
SFSR, which existed from 1727 to 1776 and from 1796 to 1927. Its administrative center was in the city of Novgorod. The governorate was located in the northwest
of the European part of the Russian Empire.
</item 67>

<item 68>
Russian language
Until the 20th century, the language's spoken form was the language of only the upper noble classes and urban population, as Russian peasants from the
countryside continued to speak in their own dialects. By the mid-20th century, such dialects were forced out with the introduction of the compulsory education
system that was established by the Soviet government. Despite the formalization of Standard Russian, some nonstandard dialectal features (such as fricative [ɣ]
in Southern Russian dialects) are still observed in colloquial speech.
</item 68>

<item 69>
Kazakhstan
It shares borders of 6,846 kilometres (4,254 mi) with Russia, 2,203 kilometres (1,369 mi) with Uzbekistan, 1,533 kilometres (953 mi) with China, 1,051
kilometres (653 mi) with Kyrgyzstan, and 379 kilometres (235 mi) with Turkmenistan. Major cities include Nur-Sultan, Almaty, Karagandy, Shymkent, Atyrau, and
Oskemen. It lies between latitudes 40° and 56° N, and longitudes 46° and 88° E. While located primarily in Asia, a small portion of Kazakhstan is also located
west of the Urals in Eastern Europe.Kazakhstan's terrain extends west to east from the Caspian Sea to the Altay Mountains and north to south from the plains of
Western Siberia to the oases and deserts of Central Asia. The Kazakh Steppe (plain), with an area of around 804,500 square kilometres (310,600 sq mi), occupies
one-third of the country and is the world's largest dry steppe region.
</item 69>

<item 70>
Yaroslavl
Yaroslavl () is a city and the administrative center of Yaroslavl Oblast, Russia, located northeast of Moscow. The historic part of the city, a World Heritage
Site, is located at the confluence of the Volga and the Kotorosl Rivers. It is one of the Golden Ring cities, a group of historic cities northeast of Moscow
that have played an important role in Russian history. In 2010, the city had a population of 591,486.
</item 70>

<item 71>
Shostakovich Peninsula
Shostakovich Peninsula is an ice-covered peninsula lying north of Stravinsky Inlet and extending into Bach Ice Shelf in southern Alexander Island, Antarctica.
The peninsula was first mapped by Directorate of Overseas Surveys from satellite imagery of Antarctica supplied by U.S. National Aeronautics and Space
Administration in cooperation with U.S. Geological Survey. Named by United Kingdom Antarctic Place-Names Committee after Dmitri Shostakovich, Russian composer
(1906-1975). Shostakovich Peninsula is one of the eight peninsulas of Alexander Island.
</item 71>

<item 72>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 72>

<item 73>
Embassy of Canada in Moscow
The Embassy of Canada to Russia in Moscow is the diplomatic mission of Canada to Russia. Included in its mandate are the countries of Armenia and Uzbekistan. It
also provides visa services to residents of Belarus, Kazakhstan, Kyrgyzstan and Tajikistan.
</item 73>

<item 74>
Dissolution of the Soviet Union
On September 30, 1989, thousands of Belorussians, denouncing local leaders, marched through Minsk to demand additional cleanup of the 1986 Chernobyl disaster
site in Ukraine. Up to 15,000 protesters wearing armbands bearing radioactivity symbols and carrying the banned red-and-white Belorussian national flag filed
through torrential rain in defiance of a ban by local authorities. Later, they gathered in the city center near the government's headquarters, where speakers
demanded resignation of Yefrem Sokolov, the republic's Communist Party leader, and called for the evacuation of half a million people from the contaminated
zones.
</item 74>

<item 75>
Moscow Kremlin
The Moscow Kremlin (Russian: Моско́вский Кремль, tr. Moskovskiy Kreml, IPA: (mɐˈskofskjɪj krjemlj)), usually referred to as the Kremlin, is a fortified complex
at the heart of Moscow, overlooking the Moskva River to the south, Saint Basil's Cathedral and Red Square to the east, and the Alexander Garden to the west. It
is the best known of the kremlins (Russian citadels) and includes five palaces, four cathedrals, and the enclosing Kremlin Wall with Kremlin towers. Also within
this complex is the Grand Kremlin Palace that was formerly the tsar's Moscow residence. The complex serves as the official residence of the President of the
Russian Federation.
</item 75>

<item 76>
Leninsk-Kuznetsky District
Leninsk-Kuznetsky District (, ) is an administrative district (raion), one of the nineteen in Kemerovo Oblast, Russia. As a municipal division, it is
incorporated as Leninsk-Kuznetsky Municipal District. It is located in the west of the oblast. The area of the district is . Its administrative center is the
city of Leninsk-Kuznetsky (which is not administratively a part of the district). Population: 27,825 (2002 Census);
</item 76>

<item 77>
Bondary
Bondary is a village in the administrative district of Gmina Michałowo, within Białystok County, Podlaskie Voivodeship, in north-eastern Poland, close to the
border with Belarus. It lies approximately south-east of Michałowo and south-east of the regional capital Białystok.
</item 77>

<item 78>
Caucasus Governorate
Caucasus Governorate (, "Kavkazskaya guberniya") was an administrative division (a "guberniya") of the Russian Empire, which existed from 1802 until 1822. Its
seat was located in Georgiyevsk. The governorate was located in the south of the European part of the Russian Empire. In 1822, the governorate was abolished and
transformed into Caucasus Oblast, with the administrative center in Stavropol.
</item 78>

<item 79>
Vladimir Rapoport
Vladimir Abramovich Rapoport (; 6 November 1907, Vitebsk – 17 June 1975, Moscow) was a Soviet cinematographer. Vladimir Rapoport received the Stalin Prize four
times: in 1942, 1946, 1949, 1951 and the USSR State Prize in 1971.
</item 79>

<item 80>
Anatoly Chubais
Anatoly Borisovich Chubais (; born 16 June 1955) is a Russian politician and businessman of Russian and Jewish origin who was responsible for privatization in
Russia as an influential member of Boris Yeltsin's administration in the early 1990s. During this period, he was a key figure in introducing market economy and
the principles of private ownership to Russia after the fall of the Soviet Union.
</item 80>

<item 81>
Archangelgorod Governorate
Archangelgorod Governorate (, "Arkhangelogorodskaya guberniya"), or the Government of Archangelgorod, was an administrative division (a "guberniya") of the
Tsardom of Russia and then the Russian Empire, which existed from 1708 until 1780. Its seat was in Archangel (modern Arkhangelsk). The governorate was located
in the north of the Russian Empire and bordered Siberia Governorate in the east, Kazan Governorate in the southeast, Moscow and Ingermanland Governorates in the
southwest, Sweden (later independent Finland) in the west, and Norway in north-west. In the north, the governorate was limited by the White and Barents Seas.
</item 81>

<item 82>
Londonskaya Hotel
The building housing the Londonskaya Hotel was originally constructed between 1826–1828 as a private residence, designed by architect Francesco Boffo in the
early Italian Renaissance style. The hotel was opened in 1846 by Jean-Batiste Karuta, a French confectioner. It was significantly remodeled from 1899–1900 by
architect J.M. Dmitrenko, and renovated in 1988. The name of the hotel, like the nearby "Bristol Hotel", is thought to have suggested luxury at that time.
</item 82>

<item 83>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 83>

<item 84>
Pitkyaranta
Pitkyaranta (; ; ) is a town and the administrative center of Pitkyarantsky District of the Republic of Karelia, Russia, located on the northeastern coast of
Lake Ladoga. Population:
</item 84>

<item 85>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 85>

<item 86>
Rodnowo
Rodnowo () is a village in the administrative district of Gmina Bartoszyce, within Bartoszyce County, Warmian-Masurian Voivodeship, in northern Poland, close to
the border with the Kaliningrad Oblast of Russia. It lies approximately west of Bartoszyce and north of the regional capital Olsztyn.
</item 86>

<item 87>
Krasnolipie
Krasnolipie () is a village in the administrative district of Gmina Braniewo, within Braniewo County, Warmian-Masurian Voivodeship, in northern Poland, close to
the border with the Kaliningrad Oblast of Russia. It lies approximately east of Braniewo and north-west of the regional capital Olsztyn.
</item 87>

<item 88>
Semikarakorsky District
Semikarakorsky District () is an administrative and municipal district (raion), one of the forty-three in Rostov Oblast, Russia. It is located in the center of
the oblast. The area of the district is . Its administrative center is the town of Semikarakorsk. Population: 52,833 (2010 Census); The population of
Semikarakorsk accounts for 45.2% of the district's total population.
</item 88>

<item 89>
KVN
For more than 20 years TV broadcasts of KVN games receive the highest ratings in Russia. The popularity of the game is so high that even politicians use it as
an opportunity to gain extra points, Boris Yeltsin, Vladimir Putin and Dmitry Medvedev attended games played before the elections. The game of KVN helps in
interstate relationships. The CIS–Israel game broadcast on September 19, 1992 helped in warming up relationships between the two countries (mostly on Russia's
side). KVN became part of the culture, illustrated by the fact that it became a game of choice in Russian-speaking communities around the globe.
</item 89>

<item 90>
Kremlin Senate
The Kremlin Senate () is a building within the grounds of the Moscow Kremlin in Russia. Initially constructed from 1776 to 1787, it originally housed the Moscow
branch of the Governing Senate, the highest judiciary and legislative office of Imperial Russia. Currently, it houses the Russian presidential administration
and is a highly secured and restricted area closed to the public. At present, only the southern corner façade, opposite the Tsar Cannon can be viewed.
</item 90>

<item 91>
Leonid Brezhnev
In domestic affairs, he presided over a steady decline in morale, marked by corruption, inefficiency, and rapidly widening weakness in technological advances,
especially computers. Nevertheless he was a force for political stability inside the Kremlin, maintaining his power despite his rapidly declining health after
1975.
</item 91>

<item 92>
Ulyanovsk Oblast
Ulyanovsk Oblast (Russian: Улья́новская о́бласть, Ulyanovskaya oblast) is a federal subject of Russia (an oblast). It is located in the Volga Federal District.
Its administrative center is the city of Ulyanovsk. Population: 1,292,799 (2010 Census).
</item 92>

<item 93>
Crimean War
For over 200 years, Russia had been expanding southwards across the sparsely populated "Wild Fields" toward the warm water ports of the Black Sea that did not
freeze over like the handful of other ports available in the north. The goal was to promote year-round trade and a year-round navy.:11 Pursuit of this goal
brought the emerging Russian state into conflict with the Ukrainian Cossacks and then with the Tatars of the Crimean Khanate and Circassians. When Russia
conquered these groups and gained possession of southern Ukraine, known as New Russia during Russian imperial times, the Ottoman Empire lost its buffer zone
against Russian expansion, and Russia and the Ottoman Empire fell into direct conflict. The conflict with the Ottoman Empire also presented a religious issue of
importance, as Russia saw itself as the protector of Orthodox Christians, many of whom lived under Ottoman control and were treated as second-class citizens.(ch
1)
</item 93>

<item 94>
Elizabeth Alexeievna (Louise of Baden)
Princess Louise came to Russia in November 1792, when she was chosen by Empress Catherine II of Russia as a bride for her eldest grandson, Grand Duke Alexander
Pavlovich of Russia, the future Tsar Alexander I. Louise converted to the Orthodox Church, took the title of Grand Duchess of Russia and traded the name Louise
Maria for Elizabeth Alexeievna. She married Alexander on 28 September 1793, when he was fifteen and she was fourteen. Initially the marriage was happy.
Elizabeth was beautiful, but shy and withdrawn. She had two daughters, but both died in early childhood. During the reign of her father-in-law, Tsar Paul I,
Elizabeth supported her husband's policies and she was with him on the night of Paul’s assassination.
</item 94>

<item 95>
Bukovina
A region of Moldavia during the Middle Ages, the territory of what became known as Bukovina was, from 1774 to 1918, an administrative division of the Habsburg
Monarchy, the Austrian Empire, and Austria-Hungary. After World War I, Romania established its control over Bukovina. In 1940, the northern half of Bukovina was
annexed by the Soviet Union in violation of the Molotov–Ribbentrop Pact, and currently is part of Ukraine.
</item 95>

<item 96>
Russian Soviet Federative Socialist Republic
On April 17, 1946, the Kaliningrad Oblast — the northern portion of the former German province of East Prussia—was annexed by the Soviet Union and made part of
the Russian SFSR.
</item 96>

<item 97>
Dissolution of the Soviet Union
On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time, and the Russian
tricolor was raised in its place, symbolically marking the end of the Soviet Union. The next day, December 26, 1991, the Council of Republics, the upper chamber
of the Union's Supreme Soviet, issued a formal Declaration recognizing that the Soviet Union had ceased to exist as a state and subject of international law,
and voted both itself and the Soviet Union out of existence (the other chamber of the Supreme Soviet, the Council of the Union, had been unable to work since
December 12, 1991, when the recall of the Russian deputies left it without a quorum). The following day Yeltsin moved into Gorbachev's former office, though the
Russian authorities had taken over the suite two days earlier. By December 31, 1991, the few remaining Soviet institutions that had not been taken over by
Russia ceased operation, and individual republics assumed the central government's role.
</item 97>

<item 98>
Sevastopol International Airport
The airfield was first constructed in June 1941, during the third year of World War II. Initially it housed a military fighter aviation unit. Constructed
without a hardened runway, after the war the airfield received a concrete runway, but remained exclusively in use by the military. During the second half of the
1980s, after Mikhail Gorbachev came to power, the airfield was significantly increased and improved, as the airfield was to be used by him when travelling to
the presidential dacha on the southern coast of the Crimea, near the cape of Foros. Subsequently, it was also allowed to use the airfield for civilian purposes.
</item 98>

<item 99>
Krasnyi Mak
Krasny Mak (; ; ) is a selo in Bakhchysarai Raion of the Autonomous Republic of Crimea, a territory recognized by a majority of countries as part of Ukraine and
incorporated by Russia as the Republic of Crimea. It is located in the Crimean Mountains, southerly of Bakhchysarai. The village stretches along the Bystryanka
creek, a tributary of the river Belbek. Population:
</item 99>

<item 100>
Baljev Dol
Baljev Dol is a village in the municipality of Dimitrovgrad, Serbia. According to the 2002 census, the village has a population of 8 people. The village was
larger until the unrest in the area following the dissolution of Yugoslavia forced many relations of big-serving tennis ace Ivo Karlović to flee the area.
</item 100>
=== END ITEM id=bf938cee90ac7aec ===
