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

This file has 1 items.

=== ITEM id=370d79403429c084 ===
Gold sentences and facts:
Sentence 0: Today the boundaries of the Ukrainian language to the Russian language are still not drawn clearly, with an intermediate dialect between them, called Surzhyk, developing in Ukraine.
  Fact 0.0: The boundaries of the Ukrainian language to the Russian language are still not drawn clearly today.
  Fact 0.1: An intermediate dialect between Ukrainian and Russian, called Surzhyk, is developing in Ukraine.
Sentence 1: In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the Soviet president.
  Fact 1.0: In mid-November, The Shevchenko Ukrainian Language Society was officially registered.
  Fact 1.1: On November 19, 1989, a public gathering in Kiev attracted thousands of mourners, friends and family.
  Fact 1.2: The November 19, 1989 gathering was for the reburial in Ukraine of three inmates of Gulag Camp No. 36 in Perm in the Ural Mountains.
  Fact 1.3: The three reburied inmates were human-rights activists Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn.
  Fact 1.4: Gulag Camp No. 36 in Perm was infamous.
  Fact 1.5: The remains of the three reburied inmates were reinterred in Baikove Cemetery.
  Fact 1.6: On November 26, 1989, a day of prayer and fasting was proclaimed by Cardinal Myroslav Lubachivsky.
  Fact 1.7: Thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II and Soviet President Gorbachev.
  Fact 1.8: On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic congregations to register as legal organizations.
  Fact 1.9: The decree was proclaimed on December 1.
  Fact 1.10: The proclamation of the decree coincided with a meeting at the Vatican between the pope and the Soviet president.
Sentence 2: In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras Shevchenko.
  Fact 2.0: In late February, large public rallies took place in Kiev to protest the election laws.
  Fact 2.1: The late February rallies took place on the eve of the March 26 elections to the USSR Congress of People's Deputies.
  Fact 2.2: The late February rallies called for the resignation of Volodymyr Scherbytsky, first secretary of the Communist Party of Ukraine.
  Fact 2.3: Volodymyr Scherbytsky was lampooned as 'the mastodon of stagnation.'
  Fact 2.4: The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev.
  Fact 2.5: On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv.
  Fact 2.6: The February 26, 1989 Lviv service marked the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras Shevchenko.

Retrieved items:
<item 1>
Kofi Annan
On 23 February 2012, Annan was appointed as the UN-Arab League envoy to Syria, in an attempt to end the civil war taking place. He developed a six-point plan
for peace:
</item 1>

<item 2>
Khan Tuman
Khan Tuman () is a village in northern Syria, administratively part of the Mount Simeon District of Aleppo Governorate, located southwest of Aleppo. Nearby
localities include Urum al-Kubrah, Urum al-Sughrah, al-Shaykh Ali and al-Zurbah. According to the Syria Central Bureau of Statistics, Khan Tuman had a
population of 2,781 in the 2004 census. The village is built on a hill located just east of the Queiq River. It is known for its historical "caravanserai" which
dates back to 1189.
</item 2>

<item 3>
2011 Latvian presidential election
Indirect presidential elections were held in Latvia on 2 June 2011. Incumbent president Valdis Zatlers was standing again, as well as Andris Bērziņš (Saeima
member for the Union of Greens and Farmers), a former head of SEB Unibanka (not to be confused with Andris Bērziņš, former PM from Latvia's First Party/Latvian
Way); Bērziņš was nominated by five Saeima members of the Union of Greens and Farmers just two days before the nomination deadline, although the party was
assumed to back Zatlers for reelection.
</item 3>

<item 4>
Zhukovsky District, Kaluga Oblast
Zhukovsky District () is an administrative and municipal district (raion), one of the twenty-four in Kaluga Oblast, Russia. It is located in the northeast of
the oblast. The area of the district is . Its administrative center is the town of Zhukov. Population: 46,180 (2002 Census); The population of Zhukov accounts
for 24.8% of the district's total population.
</item 4>

<item 5>
Slavs
The first half of the 20th century in Russia and the Soviet Union was marked by a succession of wars, famines and other disasters, each accompanied by
large-scale population losses. Stephen J. Lee estimates that, by the end of World War II in 1945, the Russian population was about 90 million fewer than it
could have been otherwise.
</item 5>

<item 6>
Ukraine
Following the Invasion of Poland in September 1939, German and Soviet troops divided the territory of Poland. Thus, Eastern Galicia and Volhynia with their
Ukrainian population became part of Ukraine. For the first time in history, the nation was united.In 1940, the Soviets annexed Bessarabia and northern Bukovina.
The Ukrainian SSR incorporated the northern and southern districts of Bessarabia, northern Bukovina, and the Hertsa region. But it ceded the western part of the
Moldavian Autonomous Soviet Socialist Republic to the newly created Moldavian Soviet Socialist Republic. These territorial gains of the USSR were
internationally recognized by the Paris peace treaties of 1947.
</item 6>

<item 7>
Dmitry Borisovich
Dmitry Borisovich (; 11 September 1253, Rostov – 1294, Rostov) was a Russian nobleman. He was the eldest of the three sons of Prince Rostov Boris Vasylkovych
from his marriage to Princess Maria Yaroslavna of Murom. He was Prince of Rostov (1278–1286 and 1288–1294) and Prince of Uglich (1285–1288).
</item 7>

<item 8>
Tögs-Ochiryn Namnansüren
Tögs-Ochiryn Namnansüren (; ; ; 1878 – April 1919), full title "Sain Noyon Khan Namnansüren" (, Good noyon khan Namnansüren), was a powerful hereditary prince
and prominent early 20th-century Mongolian independence leader. He served as the first prime minister of Autonomous Mongolia in the government of the Bogd Khan
from 1912 until 1915, when the office of prime minister was abolished. He was then appointed minister of the army.
</item 8>

<item 9>
Iran
The President is responsible for the implementation of the Constitution and for the exercise of executive powers, except for matters directly related to the
Supreme Leader, who has the final say in all matters. The President appoints and supervises the Council of Ministers, coordinates government decisions, and
selects government policies to be placed before the legislature. Eight Vice-Presidents serve under the President, as well as a cabinet of twenty-two ministers,
who must all be approved by the legislature.
</item 9>

<item 10>
Ulyanovsk Oblast
Ulyanovsk Oblast (Russian: Улья́новская о́бласть, Ulyanovskaya oblast) is a federal subject of Russia (an oblast). It is located in the Volga Federal District.
Its administrative center is the city of Ulyanovsk. Population: 1,292,799 (2010 Census).
</item 10>

<item 11>
Natalia Morar
Natalia Morar (, ; born 12 January 1984 in Kotovsk, Moldavian SSR) is a Moldovan investigative journalist for the Russian magazine "New Times". She was a
permanent resident of Russia until she was expelled in December 2007, presumably for exposing corruption in Russia. Born in Moldova, she moved to Russia in 2002
to study sociology at the Moscow State University, which she graduated in 2007. Morar applied for Russian citizenship, which she was supposed to get in April
2008, but the citizenship was denied citing national security reasons.
</item 11>

<item 12>
Mátyás Szűrös
Mátyás Szűrös (Hungarian pronunciation: [ˈmaːcaːʃ ˈsyːrøʃ]; born 11 September 1933 in Püspökladány) is a Hungarian politician. He served as provisional
President of the Republic from 23 October 1989 to 2 May 1990. His presidency occurred during Hungary's transition from Communism to democratic government.Szűrös
served as Speaker of the National Assembly of Hungary from March 1989 to May 1990. In the fall of 1989, as part of an agreement between the Communists and the
opposition to establish multiparty democracy, the 1949 Constitution was almost completely rewritten to remove its Communist character. The Presidential Council,
the country's Communist-era collective presidency, was dissolved. Under the Constitution, Szűrös became provisional president until the election. Soon after
taking office on 23 October he made the official proclamation that Hungary had removed the "People's Republic" from its constitutional name and was now the
"Republic of Hungary."
</item 12>

<item 13>
Modern history
The Russian Civil War was a multi-party war that occurred within the former Russian Empire after the Russian provisional government collapsed and the Soviets
under the domination of the Bolshevik party assumed power, first in Petrograd (St. Petersburg) and then in other places. In the wake of the October Revolution,
the old Russian Imperial Army had been demobilized; the volunteer-based Red Guard was the Bolsheviks' main military force, augmented by an armed military
component of the Cheka, the Bolshevik state security apparatus. There was an instituted mandatory conscription of the rural peasantry into the Red Army.
Opposition of rural Russians to Red Army conscription units was overcome by taking hostages and shooting them when necessary in order to force compliance.
Former Tsarist officers were utilized as "military specialists" (voenspetsy), taking their families hostage in order to ensure loyalty. At the start of the war,
three-fourths of the Red Army officer corps was composed of former Tsarist officers. By its end, 83% of all Red Army divisional and corps commanders were
ex-Tsarist soldiers.
</item 13>

<item 14>
Dialect
Today the boundaries of the Ukrainian language to the Russian language are still not drawn clearly, with an intermediate dialect between them, called Surzhyk,
developing in Ukraine.
</item 14>

<item 15>
Russia
Judiciary: The Constitutional Court, Supreme Court and lower federal courts, whose judges are appointed by the Federation Council on the recommendation of the
President, interpret laws and can overturn laws they deem unconstitutional.The president is elected by popular vote for a six-year term (eligible for a second
term, but not for a third consecutive term). Ministries of the government are composed of the Premier and his deputies, ministers, and selected other
individuals; all are appointed by the President on the recommendation of the Prime Minister (whereas the appointment of the latter requires the consent of the
State Duma). Leading political parties in Russia include United Russia, the Communist Party, the Liberal Democratic Party, and A Just Russia. In 2017, Russia
was ranked as 135th of 167 countries in the Democracy Index, compiled by The Economist Intelligence Unit, while the World Justice Project, as of 2014, ranked
Russia 80th of 99 countries surveyed in terms of rule of law.
</item 15>

<item 16>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 16>

<item 17>
Krasnyi Mak
Krasny Mak (; ; ) is a selo in Bakhchysarai Raion of the Autonomous Republic of Crimea, a territory recognized by a majority of countries as part of Ukraine and
incorporated by Russia as the Republic of Crimea. It is located in the Crimean Mountains, southerly of Bakhchysarai. The village stretches along the Bystryanka
creek, a tributary of the river Belbek. Population:
</item 17>

<item 18>
Dissolution of the Soviet Union
This liberalization, however, fostered nationalist movements and ethnic disputes within the Soviet Union. It also led indirectly to the revolutions of 1989, in
which Soviet-imposed communist regimes of the Warsaw Pact were peacefully toppled (Romania excepted), which in turn increased pressure on Gorbachev to introduce
greater democracy and autonomy for the Soviet Union's constituent republics. Under Gorbachev's leadership, the Communist Party of the Soviet Union in 1989
introduced limited competitive elections to a new central legislature, the Congress of People's Deputies (although the ban on other political parties was not
lifted until 1990).
</item 18>

<item 19>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 19>

<item 20>
Yosyf Zisels
He was a member of the Ukrainian Helsinki group (UHG), involved in the samizdat movement, human rights activist, prominent activist in the Jewish movement in
Ukraine, and a political prisoner.
</item 20>

<item 21>
Nikita Belykh
Nikita Belykh was born on June 13, 1975. He graduated from Perm State University. In 1998 he became vice president of the Perm Financial-Industrial Group. In
2001 Belykh was first elected to the Legislative Assembly of the Perm Oblast, where he became chairman of the committee on economic policy and taxation.
</item 21>

<item 22>
Josip Broz Tito
In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April
1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to
respond to a similar invasion of Yugoslavia.
</item 22>

<item 23>
Stozhary
Festival Stozhary is the international actors film festival which takes place in Kiev, Ukraine. The name of the festival is an Old Slavonic counterpart for the
asterism of Pleiades. In the mythology of ancient Greece Pleiads were the 7 beautiful daughters of the Titan Atlas and the sea-nymph Pleione. Turned into 7
birds by Zeus they later became 7 bright stars, which formed beautiful constellation.
</item 23>

<item 24>
Yuri Chesnokov (volleyball)
Yuri Borisovich Chesnokov (; January 22, 1933 – May 30, 2010) was a Russian volleyball player who competed for the Soviet Union in the 1964 Summer Olympics. He
was born in Moscow.
</item 24>

<item 25>
Russian Synodal Bible
The Russian Synodal Bible (Russian: Синодальный перевод, The Synodal Translation) is a Russian non-Church Slavonic translation of the Bible commonly used by the
Russian Orthodox Church, Russian Baptists and other Protestant as well as Roman Catholic communities in Russia.
</item 25>

<item 26>
Russian Soviet Federative Socialist Republic
The Russian SFSR was controlled by the Communist Party of the Soviet Union, until the abortive 1991 August coup, which prompted President Yeltsin to suspend the
recently created Communist Party of the Russian Soviet Federative Socialist Republic.
</item 26>

<item 27>
Vadim Spiridonov
Vadim Semyonovich Spiridonov (; 14 October 1944 – 7 December 1989) was a Soviet film actor, film director. Honored Artist of the RSFSR (1984). Winner of the
State Prize of the USSR (1979), Winner of the Lenin Komsomol Prize (1980).
</item 27>

<item 28>
Soviet Union–United States relations
The relations between the United States of America and the Union of Soviet Socialist Republics (1922 -- 1991) succeeded the previous relations from 1776 to 1917
and predate today's relations that began in 1992. Full diplomatic relations between the two countries were established late due to mutual hostility. During
World War II, the two countries were briefly allies. At the end of the war, the first signs of post-war mistrust and hostility began to appear between the two
countries, escalating into the Cold War; a period of tense hostile relations, with periods of détente.
</item 28>

<item 29>
Victor-class submarine
The Victor class, Soviet designations Project 671 "Yorsh, Project 671RT "Syomga and Project 671RTM/RTMK "Shchuka", (NATO reporting names Victor I, Victor II and
Victor III respectively), are series of nuclear-powered attack submarines built in the Soviet Union and operated by the Soviet Navy. Since 1960s, 48 units were
built in total of the last remaining units are currently in service with the Russian Navy. The Victor-class submarines featured a teardrop shape, which allowed
them to travel at high speed. These vessels were primarily designed to protect Soviet surface fleets and to attack American ballistic missile submarines.
Project 671 begun in 1959 and design task was assigned to SKB-143, one of the two predecessors (the other being OKB-16) of the famous Malachite Central Design
Bureau, which would eventually become one of the three Soviet/Russian submarine design centers, along with Rubin Design Bureau and Lazurit Central Design
Bureau.
</item 29>

<item 30>
Vladimir-Suzdal
Vladimir-Suzdal (, "Vladimirsko-Suzdal'skaya"), also Vladimir-Suzdalian Rus' formally known as the Grand Duchy of Vladimir (1157–1331) (,
"Vladimiro-Suzdal'skoye knyazhestvo"; ), was one of the major principalities that succeeded Kievan Rus' in the late 12th century, centered in
Vladimir-on-Klyazma. With time the principality grew into a grand duchy divided into several smaller principalities. After being conquered by the Mongol Empire,
the principality became a self-governed state headed by its own nobility. A governorship of principality, however, was prescribed by a Khan declaration (jarlig)
issued from the Golden Horde to a noble family of any of smaller principalities.
</item 30>

<item 31>
Kremlin Senate
The Kremlin Senate () is a building within the grounds of the Moscow Kremlin in Russia. Initially constructed from 1776 to 1787, it originally housed the Moscow
branch of the Governing Senate, the highest judiciary and legislative office of Imperial Russia. Currently, it houses the Russian presidential administration
and is a highly secured and restricted area closed to the public. At present, only the southern corner façade, opposite the Tsar Cannon can be viewed.
</item 31>

<item 32>
Yasyn Khamid
Khamid is product of youth team systems of UFK Kharkiv. He spent 6 years played for FC Metalurh Donetsk Reserves and Youth Team and went on loan in the
Ukrainian First League club FC Stal Alchevsk. He made his debut for FC Stal entering as a second-half substitute against FC Zirka Kirovohrad on 26 July 2014 in
Ukrainian First League.
</item 32>

<item 33>
Dissolution of the Soviet Union
On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time, and the Russian
tricolor was raised in its place, symbolically marking the end of the Soviet Union. The next day, December 26, 1991, the Council of Republics, the upper chamber
of the Union's Supreme Soviet, issued a formal Declaration recognizing that the Soviet Union had ceased to exist as a state and subject of international law,
and voted both itself and the Soviet Union out of existence (the other chamber of the Supreme Soviet, the Council of the Union, had been unable to work since
December 12, 1991, when the recall of the Russian deputies left it without a quorum). The following day Yeltsin moved into Gorbachev's former office, though the
Russian authorities had taken over the suite two days earlier. By December 31, 1991, the few remaining Soviet institutions that had not been taken over by
Russia ceased operation, and individual republics assumed the central government's role.
</item 33>

<item 34>
Iran
On November 4, 1979, a group of students seized the United States Embassy and took the embassy with 52 personnel and citizens hostage, after the United States
refused to return Mohammad Reza Pahlavi to Iran to face trial in the court of the new regime. Attempts by the Jimmy Carter administration to negotiate for the
release of the hostages, and a failed rescue attempt, helped force Carter out of office and brought Ronald Reagan to power. On Jimmy Carter's final day in
office, the last hostages were finally set free as a result of the Algiers Accords.
</item 34>

<item 35>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 35>

<item 36>
Russian language
Russian (ру́сский язы́к, russkiy yazyk, pronounced [ˈruskʲɪj jɪˈzɨk] ( listen)) is an East Slavic language and an official language in Russia, Belarus,
Kazakhstan, Kyrgyzstan and many minor or unrecognised territories. It is an unofficial but widely-spoken language in Ukraine, Latvia, Estonia, and to a lesser
extent, the other countries that were once constituent republics of the Soviet Union and former participants of the Eastern Bloc. Russian belongs to the family
of Indo-European languages and is one of the three living members of the East Slavic languages. Written examples of Old East Slavonic are attested from the 10th
century onwards.
</item 36>

<item 37>
Yaroslavl
Yaroslavl () is a city and the administrative center of Yaroslavl Oblast, Russia, located northeast of Moscow. The historic part of the city, a World Heritage
Site, is located at the confluence of the Volga and the Kotorosl Rivers. It is one of the Golden Ring cities, a group of historic cities northeast of Moscow
that have played an important role in Russian history. In 2010, the city had a population of 591,486.
</item 37>

<item 38>
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 38>

<item 39>
Chelyabinsk
Chelyabinsk () is a city and the administrative center of Chelyabinsk Oblast, Russia, located in the northeast of the oblast, south of Yekaterinburg, just to
the east of the Ural Mountains, on the Miass River, on the border of Europe and Asia. Population:
</item 39>

<item 40>
Dissolution of the Soviet Union
On September 30, 1989, thousands of Belorussians, denouncing local leaders, marched through Minsk to demand additional cleanup of the 1986 Chernobyl disaster
site in Ukraine. Up to 15,000 protesters wearing armbands bearing radioactivity symbols and carrying the banned red-and-white Belorussian national flag filed
through torrential rain in defiance of a ban by local authorities. Later, they gathered in the city center near the government's headquarters, where speakers
demanded resignation of Yefrem Sokolov, the republic's Communist Party leader, and called for the evacuation of half a million people from the contaminated
zones.
</item 40>

<item 41>
Kievan Rus'
Prior to the emergence of Kievan Rus' in the 9th century AD, the lands between the Baltic Sea and Black Sea were primarily populated by eastern Slavic tribes.
In the northern region around Novgorod were the Ilmen Slavs and neighboring Krivichi, who occupied territories surrounding the headwaters of the West Dvina,
Dnieper, and Volga Rivers. To their north, in the Ladoga and Karelia regions, were the Finnic Chud tribe. In the south, in the area around Kiev, were the
Poliane, a group of Slavicized tribes with Iranian origins, the Drevliane to the west of the Dnieper, and the Severiane to the east. To their north and east
were the Vyatichi, and to their south was forested land settled by Slav farmers, giving way to steppelands populated by nomadic herdsmen.
</item 41>

<item 42>
Uzbekistan
Following 11 September 2001 terrorist attacks in the U.S., Uzbekistan approved the U.S. Central Command's request for access to an air base, the Karshi-Khanabad
airfield, in southern Uzbekistan. However, Uzbekistan demanded that the U.S. withdraw from the airbases after the Andijan massacre and the U.S. reaction to this
massacre. The last US troops left Uzbekistan in November 2005.
</item 42>

<item 43>
Abdolali Bazargan
Abdolali Bazargan ( ; born 14 August 1943 in Tehran, Iran) is an Iranian liberal politician, writer and intellectual who is current deputy leader of Freedom
Movement of Iran. He was one of five major figures in the Green Movement to author a manifesto calling for the resignation of Iranian President Mahmoud
Ahmadinejad in 2009.
</item 43>

<item 44>
Russian language
In the 20th century, Russian was mandatorily taught in the schools of the members of the old Warsaw Pact and in other countries that used to be satellites of
the USSR. In particular, these countries include Poland, Bulgaria, the Czech Republic, Slovakia, Hungary, Albania, former East Germany and Cuba. However,
younger generations are usually not fluent in it, because Russian is no longer mandatory in the school system. According to the Eurobarometer 2005 survey,
though, fluency in Russian remains fairly high (20–40%) in some countries, in particular those where the people speak a Slavic language and thereby have an edge
in learning Russian (namely, Poland, Czech Republic, Slovakia, and Bulgaria).
</item 44>

<item 45>
Victor Denisov
Victor L. Denisov (Victor Leonovich Denisov) (17 January 1944, Moscow, USSR) – a Russian playwright. The author of 33 plays. Known for depicting reality in
forms and displays that are not typical to the Russian theater. A member of the Moscow Writers Union (1995) and of the Theater Workers Union of the Russian
Federation. A specialist in American 20th century drama. A translator of more than 20 plays from English, as well as of novels, novellas, short stories and
essays. Ph.D. in philology (1982).
</item 45>

<item 46>
Yasyn Khamid
Yasyn Khamid (; born 10 January 1993 in Kharkiv, Ukraine) is a professional Ukrainian football striker of Egyptian descent who last played for Zira FK in the
Azerbaijan Premier League.
</item 46>

<item 47>
Crimean War
For over 200 years, Russia had been expanding southwards across the sparsely populated "Wild Fields" toward the warm water ports of the Black Sea that did not
freeze over like the handful of other ports available in the north. The goal was to promote year-round trade and a year-round navy.:11 Pursuit of this goal
brought the emerging Russian state into conflict with the Ukrainian Cossacks and then with the Tatars of the Crimean Khanate and Circassians. When Russia
conquered these groups and gained possession of southern Ukraine, known as New Russia during Russian imperial times, the Ottoman Empire lost its buffer zone
against Russian expansion, and Russia and the Ottoman Empire fell into direct conflict. The conflict with the Ottoman Empire also presented a religious issue of
importance, as Russia saw itself as the protector of Orthodox Christians, many of whom lived under Ottoman control and were treated as second-class citizens.(ch
1)
</item 47>

<item 48>
Federalism
The post-Imperial nature of Russian subdivision of government changed towards a generally autonomous model which began with the establishment of the USSR (of
which Russia was governed as part). It was liberalized in the aftermath of the Soviet Union, with the reforms under Boris Yeltsin preserving much of the Soviet
structure while applying increasingly liberal reforms to the governance of the constituent republics and subjects (while also coming into conflict with Chechen
secessionist rebels during the Chechen War). Some of the reforms under Yeltsin were scaled back by Vladimir Putin.
</item 48>

<item 49>
Ravil Aryapov
Ravil Velimukhamedovich Aryapov (; born February 1, 1948 in Stavropol, now Tolyatti) is a Russian professional football coach and a former player. As of July
2009, he is an assistant coach with the reserve team of FC Krylia Sovetov Samara.
</item 49>

<item 50>
Oleg Petrovich Orlov
Oleg Petrovich Orlov (born April 4, 1953 in Moscow) is a biologist, participator in post-soviet human rights movements in Russia, chairman of the Board of Human
Rights Center “Memorial,” executive board member of the Center's International, Historic-Educational Society. From 2004-2006 was in the President of the Russian
Federation's council for the development of civil society and human rights institutions. Laureate of the “For Freedom of Thought” award, given in honor of
Andrei Sakharov (2009). Member of the federal political council movement “Solidarity.”
</item 50>

<item 51>
Yakov Chubin
Yakov Chubin also known as Yakov Shub (Mstsislaw, Mogilyov Governorate, 1893 – Moscow, November 1956) served as the seventh General Secretary of the Communist
Party of the Turkmen SSR.
</item 51>

<item 52>
Vitaliy Kononov
Vitaly Mykolayovych Kononov (; born 2 April 1950 in Kobuleti, Adjara) was a candidate in the 2004 Ukrainian presidential election, nominated by the Green Party
of Ukraine, which he then chaired. He was a national deputy of Ukraine, and been concerned with issues such as youth politics, physical training and sport.
Since 1999, he has been a member of the Board of Ukrainian-wide union of democratic forces "Consent". He was also a presidential candidate in 1999, receiving
0.29% of the votes and finished 11th of 13 candidates.
</item 52>

<item 53>
Sevastopol International Airport
The airfield was first constructed in June 1941, during the third year of World War II. Initially it housed a military fighter aviation unit. Constructed
without a hardened runway, after the war the airfield received a concrete runway, but remained exclusively in use by the military. During the second half of the
1980s, after Mikhail Gorbachev came to power, the airfield was significantly increased and improved, as the airfield was to be used by him when travelling to
the presidential dacha on the southern coast of the Crimea, near the cape of Foros. Subsequently, it was also allowed to use the airfield for civilian purposes.
</item 53>

<item 54>
Beryslav Raion
Beryslav Raion (, ) is one of the 18 administrative raions (a "district") of Kherson Oblast in southern Ukraine. Its administrative center is located in the
city of Beryslav. Its population was 55,976 as of the 2001 Ukrainian Census. Current population:
</item 54>

<item 55>
Rostov
Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake
Nero, northeast of Moscow. Population:
</item 55>

<item 56>
Azerbaijan People's Government
This militia started a bloodless coup on November 18, 1945 and by November 21, 1945 they had captured all remaining government posts in the province, and
Iranian Azerbaijan "became an autonomous republic under the direction of a 39-member national executive committee".  The reality of the power seems to have been
exercised by Mohammed Biriya, the Minister of Propaganda and head of the local secret police.At the same time, the US was steadily increasing its military
assistance to the Iranian government. Under pressure by the Western powers, the Soviet Union revoked its support of the newly created state and the Iranian
military succeeded in re-establishing Iranian rule in November 1946. According to Tadeusz Swietochowski:
</item 56>

<item 57>
List of leaders of the Soviet Union
Under the 1977 Constitution of the Union of Soviet Socialist Republics (USSR), the Chairman of the Council of Ministers was the head of government and the
Chairman of the Presidium of the Supreme Soviet was the head of state. The office of the Chairman of the Council of Ministers was comparable to a prime minister
in the First World, whereas the office of the Chairman of the Presidium was comparable to a president in the First World. In the Soviet Union's seventy - year
history there was no official leader of the Soviet Union office, but during most of that era there was a de facto top leader who usually led the country through
the office of the Premier or the office of the General Secretary of the Communist Party of the Soviet Union (CPSU). In the ideology of Vladimir Lenin the head
of the Soviet state was a collegiate body of the vanguard party (see What Is to Be Done?).
</item 57>

<item 58>
Leonid Brezhnev
Leonid Ilyich Brezhnev (; Russian: Леони́д Ильи́ч Бре́жнев, IPA: [lʲɪɐˈnʲid ɪˈlʲjidʑ ˈbrʲeʐnʲɪf] (listen); Ukrainian: Леоні́д Іллі́ч Бре́жнєв, 19 December 1906
(O.S. 6 December) – 10 November 1982) was a Soviet politician. The fifth leader of the Soviet Union, he was General Secretary of the Central Committee of the
governing Communist Party of the Soviet Union (CPSU) from 1964 until his death in 1982. Ideologically, he was a Marxist-Leninist. He presided over the Soviet
Union's greatest involvement in world affairs, including détente with the West. But he also increasingly confronted the Sino-Soviet split, which divided and
weakened communist parties across the world.
</item 58>

<item 59>
Zhdanov Doctrine
The Zhdanov Doctrine (also called Zhdanovism or Zhdanovshchina; ) was a Soviet cultural doctrine developed by Central Committee secretary Andrei Zhdanov in
1946. It proposed that the world was divided into two camps: the "imperialistic", headed by the United States; and "democratic", headed by the Soviet Union. The
main principle of the Zhdanov doctrine was often summarized by the phrase "The only conflict that is possible in Soviet culture is the conflict between good and
best". Zhdanovism soon became a Soviet cultural policy, meaning that Soviet artists, writers and intelligentsia in general had to conform to the party line in
their creative works. Under this policy, artists who failed to comply with the government's wishes risked persecution. The policy remained in effect until the
death of Joseph Stalin in 1953.
</item 59>

<item 60>
Australia Day 2012 protests
The Australia Day Protests of 2012 began with a commemoration at the Aboriginal Tent Embassy in Canberra to mark its 40th Anniversary and culminated in a
security scare which saw the Prime Minister and Opposition Leader of Australia escorted from a nearby Canberra venue amidst rowdy protesters. The protesters had
been advised of the leaders' whereabouts and misinformed of a statement by the opposition leader in relation to the Tent Embassy by a union official who had
received information about Abbott's statement and whereabouts from the prime minister's office.
</item 60>

<item 61>
Anatoly Chubais
Anatoly Borisovich Chubais (; born 16 June 1955) is a Russian politician and businessman of Russian and Jewish origin who was responsible for privatization in
Russia as an influential member of Boris Yeltsin's administration in the early 1990s. During this period, he was a key figure in introducing market economy and
the principles of private ownership to Russia after the fall of the Soviet Union.
</item 61>

<item 62>
Vladimir Rapoport
Vladimir Abramovich Rapoport (; 6 November 1907, Vitebsk – 17 June 1975, Moscow) was a Soviet cinematographer. Vladimir Rapoport received the Stalin Prize four
times: in 1942, 1946, 1949, 1951 and the USSR State Prize in 1971.
</item 62>

<item 63>
Battle of Sinop
The Battle of Sinop, or the Battle of Sinope, was a Russian naval victory over the Ottoman Empire during the Crimean War that took place on 30 November 1853 at
Sinop, a sea port in northern Anatolia, when a squadron of Imperial Russian warships struck and defeated a squadron of Ottoman ships anchored in the harbor. The
battle was a contributing factor to bringing France and Britain into the conflict. It is commemorated in Russia as a Day of Military Honour.
</item 63>

<item 64>
Moscow Kremlin
The Moscow Kremlin (Russian: Моско́вский Кремль, tr. Moskovskiy Kreml, IPA: (mɐˈskofskjɪj krjemlj)), usually referred to as the Kremlin, is a fortified complex
at the heart of Moscow, overlooking the Moskva River to the south, Saint Basil's Cathedral and Red Square to the east, and the Alexander Garden to the west. It
is the best known of the kremlins (Russian citadels) and includes five palaces, four cathedrals, and the enclosing Kremlin Wall with Kremlin towers. Also within
this complex is the Grand Kremlin Palace that was formerly the tsar's Moscow residence. The complex serves as the official residence of the President of the
Russian Federation.
</item 64>

<item 65>
Slavyansky District
Slavyansky District () is an administrative district (raion), one of the thirty-eight in Krasnodar Krai, Russia. As a municipal division, it is incorporated as
Slavyansky Municipal District. It is located in the west of the krai. The area of the district is . Its administrative center is the town of Slavyansk-na-Kubani
(which is not administratively a part of the district). Population:
</item 65>

<item 66>
David Chavchavadze
Prince David Chavchavadze (May 20, 1924 – October 5, 2014) was an American author and a former Central Intelligence Agency (CIA) officer of Georgian-Russian
origin.
</item 66>

<item 67>
Josip Broz Tito
Tito's visits to the United States avoided most of the Northeast due to large minorities of Yugoslav emigrants bitter about communism in Yugoslavia. Security
for the state visits was usually high to keep him away from protesters, who would frequently burn the Yugoslav flag. During a visit to the United Nations in the
late 1970s emigrants shouted "Tito murderer" outside his New York hotel, for which he protested to United States authorities.
</item 67>

<item 68>
Autograph (Russian band)
After a triumphal success and exhaustive touring throughout the USSR, Autograph became the first Soviet rock-group to achieve commercial success in the West,
having toured more than 30 countries. On July 13, 1985, the band - the only one to represent the entire Eastern Europe - took part in Bob Geldof's Live Aid
concert, performing before more than 2.5 billion people worldwide (transmitted live from Moscow). The signature song they performed was "Нам нужен мир" (or "Nam
Nuzhen Mir - We Need Peace").
</item 68>

<item 69>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 69>

<item 70>
Ar-Namys
Ar-Namys (, meaning "Dignity") is a political party in Kyrgyzstan founded on July 9, 1999 by former Prime Minister Felix Kulov. The party quickly became the
nation's leading opposition party but was barred from the 2000 parliamentary elections. However, since the party was barred its members formed a bloc with the
Democratic Movement of Kyrgyzstan. With Kulov serving time for criminal charges, the party's members worked over the next years to both clear his name and
establish a broad opposition coalition.
</item 70>

<item 71>
Elizabeth Alexeievna (Louise of Baden)
Princess Louise came to Russia in November 1792, when she was chosen by Empress Catherine II of Russia as a bride for her eldest grandson, Grand Duke Alexander
Pavlovich of Russia, the future Tsar Alexander I. Louise converted to the Orthodox Church, took the title of Grand Duchess of Russia and traded the name Louise
Maria for Elizabeth Alexeievna. She married Alexander on 28 September 1793, when he was fifteen and she was fourteen. Initially the marriage was happy.
Elizabeth was beautiful, but shy and withdrawn. She had two daughters, but both died in early childhood. During the reign of her father-in-law, Tsar Paul I,
Elizabeth supported her husband's policies and she was with him on the night of Paul’s assassination.
</item 71>

<item 72>
Soviet calendar
While the Gregorian calendar was implemented in Soviet Russia in February 1918 by dropping the Julian dates of 1 -- 13 February 1918 pursuant to a Sovnarkom
decree, the Soviet calendar added five - and six - day work weeks between 1929 and 1940. Although the traditional seven - day week was still recognized, a day
of rest on Sunday was replaced by one day of rest in each work week. Many sources erroneously state that the weeks were organized into 30 - day months from
Roman calendar.
</item 72>

<item 73>
Molotov–Ribbentrop Pact
On 22 August, one day after the talks broke down with France and Britain, Moscow revealed that Ribbentrop would visit Stalin the next day. This happened while
the Soviets were still negotiating with the British and French missions in Moscow. With the Western nations unwilling to accede to Soviet demands, Stalin
instead entered a secret Nazi–Soviet pact. On 24 August a 10-year non-aggression pact was signed with provisions that included: consultation, arbitration if
either party disagreed, neutrality if either went to war against a third power, no membership of a group "which is directly or indirectly aimed at the other".
</item 73>

<item 74>
Imperialism
Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued
that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued
that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in
action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai,
considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
</item 74>

<item 75>
Chukotkan languages
Chukotkan (Chukotian, Chukotic) is a dialect cluster that forms one branch of the Chukotko-Kamchatkan language family. It is spoken in two autonomous regions at
the extreme northeast of Russia, bounded on the east by the Pacific and on the north by the Arctic.
</item 75>

<item 76>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 76>

<item 77>
1989 Tiananmen Square protests
Party and government leaders Name Position (s) in 1989 Deng Xiaoping Chairman of the Central Military Commission; de facto ``paramount leader ''Chen Yun
Chairman of the CPC Central Advisory Commission Zhao Ziyang General Secretary of the Communist Party of China First Vice-Chairman of the Central Military
Commission Li Peng Premier of the People's Republic of China Qiao Shi Secretary of the CPC Central Commission for Discipline Inspection Secretary of the CPC
Political and Legislative Affairs Committee Hu Qili First Secretary of the Secretariat of the Communist Party Yao Yilin First Vice Premier of the People's
Republic of China Yang Shangkun President of the People's Republic of China Vice-Chairman of the Central Military Commission Li Xiannian Chairman of the
Conference National Committee Wan Li Chairman of the Congress Standing Committee Wang Zhen Vice President of the People's Republic of China Jiang Zemin
Communist Party Shanghai Municipal Secretary Li Ximing Communist Party Beijing Municipal Secretary Zhu Rongji Mayor of Shanghai Chen Xitong Mayor of Beijing Hu
Jintao Communist Party Tibet Regional Secretary Wen Jiabao Chief of the General Office of the Communist Party of China Bold text indicates membership in the
Politburo Standing Committee Italics text indicates Great Eminent Officials
</item 77>

<item 78>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 78>

<item 79>
Krasnovishersky District
Krasnovishersky District () is an administrative district (raion) of Perm Krai, Russia; one of the thirty-three in the krai. Municipally, it is incorporated as
Krasnovishersky Municipal District. It is located in the northeast of the krai, in the valley of the Vishera River, and borders with the Komi Republic in the
north, Sverdlovsk Oblast in the east, Cherdynsky District in the west, Solikamsky District in the south, and with the territory of the town of krai significance
of Alexandrovsk in the southeast. The area of the district is . Its administrative center is the town of Krasnovishersk. Population: The population of
Krasnovishersk accounts for 71.4% of the district's total population.
</item 79>

<item 80>
Kushla
Kushla (Кушла) is a village in southern Bulgaria, Zlatograd municipality, Smolyan Province, located near the border with Greece. In the Ottoman times the town
was called Ugurli in Turkish and Kotyli in Greek. In 1918 the village was part of the Satres (bulg. Sinikovo) community. Following Greek and Bulgarian
independence, the former town and its 350 families was divided between the countries in the Neuilly treaty in 1922 until 1941 when the Axis powers opened the
borders briefly up to 1944 when Greece retook Kotyli and the local Bulgarian Muslims were since schooled in Greek language. The other part of the village lies
in the Xanthi regional unit of Greece as Kotyli (Kozludzha). The villages have a Pomak (Bulgarian Muslim) majority.
</item 80>

<item 81>
Occupation of Gori
The Occupation of Gori was the military occupation of Gori and its surrounding areas by Russian military forces, which started on 13 August 2008 as part of the
Russo-Georgian War, and ended with the withdrawal of Russian units from the city on 22 August 2008.
</item 81>

<item 82>
Alexander Danieliuk-Stefanski
Alexander Danieliuk-Stefanski (also Stefański or Ștefanski; 30 November 1897, Warsaw – 21 August 1937, Moscow) was a Polish communist politician, active in
Poland and in the Soviet Union. From 1931 to 1936, he oversaw the activities of Romanian communists in exile to the Soviet Union, and served as General
Secretary of the Romanian Communist Party (PCdR). During the period, he was seconded by Elena Filipescu, who was also his lover.
</item 82>

<item 83>
Russian language
Until the 20th century, the language's spoken form was the language of only the upper noble classes and urban population, as Russian peasants from the
countryside continued to speak in their own dialects. By the mid-20th century, such dialects were forced out with the introduction of the compulsory education
system that was established by the Soviet government. Despite the formalization of Standard Russian, some nonstandard dialectal features (such as fricative [ɣ]
in Southern Russian dialects) are still observed in colloquial speech.
</item 83>

<item 84>
Kortelisy
Kortelisy is a village in Ukraine which was destroyed on September 23, 1942 by Germany during the Nazi invasion of the Soviet Union during World War II. Almost
the entire population of 2,892 people were killed.
</item 84>

<item 85>
Ulchsky District
Ulchsky District () is an administrative and municipal district (raion), one of the seventeen in Khabarovsk Krai, Russia. It is located in the east of the krai.
The area of the district is . Its administrative center is the rural locality (a "selo") of Bogorodskoye. Population: The population of Bogorodskoye accounts
for 20.8% of the district's total population.
</item 85>

<item 86>
KVN
For more than 20 years TV broadcasts of KVN games receive the highest ratings in Russia. The popularity of the game is so high that even politicians use it as
an opportunity to gain extra points, Boris Yeltsin, Vladimir Putin and Dmitry Medvedev attended games played before the elections. The game of KVN helps in
interstate relationships. The CIS–Israel game broadcast on September 19, 1992 helped in warming up relationships between the two countries (mostly on Russia's
side). KVN became part of the culture, illustrated by the fact that it became a game of choice in Russian-speaking communities around the globe.
</item 86>

<item 87>
History of Latvia
Seven months later, the Soviet foreign minister Vyacheslav Molotov accused the Baltic states of conspiracy against the Soviet Union. On June 16, 1940,
threatening an invasion, Soviet Union issued an ultimatum demanding that the government be replaced and that an unlimited number of Soviet troops be admitted.
Knowing that the Red Army had entered Lithuania a day before, that its troops were massed along the eastern border and mindful of the Soviet military bases in
Western Latvia, the government acceded to the demands, and Soviet troops occupied the country on June 17. Staged elections were held July 14 -- 15, 1940, whose
results were announced in Moscow 12 hours before the polls closed; Soviet documents show the election results were forged. The newly elected ``People's Assembly
''declared Latvia a Socialist Soviet Republic and applied for admission into the Soviet Union on July 21. Latvia was incorporated into the Soviet Union on
August 5, 1940. Latvian diplomatic service continued to function in exile while the republic was under the Soviet control.
</item 87>

<item 88>
Dmitry Liss
Born in 1960, Dmitry Liss is a graduate of the Moscow Conservatory, where he studied with the Music Director of the Moscow Philharmonic Orchestra, Professor
Dmitry Kitayenko. Dmitry Liss began working with this orchestra as a conductor’s assistant. Upon graduation from the conservatory in 1984 he became a conductor
of the Kuzbass Symphony Orchestra. In 1991 he was appointed to the position of Chief Conductor of this orchestra and at this time became the youngest chief
conductor in Russia. Since 1995, Dmitry Liss has served as Artistic Director/Chief Conductor of the Ural Philharmonic Orchestra. Most recently, Liss was
appointed Associate Conductor of the Russian National Orchestra (1999). In 1997-1999 he was Principal Russian Conductor of the American Russian Youth Orchestra.
</item 88>

<item 89>
Alek Rapoport
Alek Rapoport (November 24, 1933, Kharkiv, Ukraine SSR – February 4, 1997, San Francisco) was a Russian Nonconformist artist, art theorist and teacher.
</item 89>

<item 90>
Myanmar
The impact of the post-election reforms has been observed in numerous areas, including ASEAN's approval of Myanmar's bid for the position of ASEAN chair in
2014; the visit by United States Secretary of State Hillary Clinton in December 2011 for the encouragement of further progress, which was the first visit by a
Secretary of State in more than fifty years, during which Clinton met with the Burmese president and former military commander Thein Sein, as well as opposition
leader Aung San Suu Kyi; and the participation of Aung San Suu Kyi's National League for Democracy (NLD) party in the 2012 by-elections, facilitated by the
government's abolition of the laws that previously barred the NLD. As of July 2013, about 100 political prisoners remain imprisoned, while conflict between the
Burmese Army and local insurgent groups continues.
</item 90>

<item 91>
1990 Polish presidential election
The leader of the Solidarity movement, Lech Wałęsa, won the first round. However, he did not earn over 50% of the vote, which led to a runoff election. Wałęsa
faced Polish - Canadian businessman Stanisław Tymiński in the second round, defeating him easily.
</item 91>

<item 92>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 92>

<item 93>
Oboyansky District
Oboyansky District () is an administrative and municipal district (raion), one of the twenty-eight in Kursk Oblast, Russia. It is located in the south of the
oblast. The area of the district is . Its administrative center is the town of Oboyan. Population: 35,815 (2002 Census); The population of Oboyan accounts for
43.7% of the district's total population.
</item 93>

<item 94>
Dissolution of the Soviet Union
In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's
Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of
stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people
participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras
Shevchenko.
</item 94>

<item 95>
Leonid Brezhnev
In domestic affairs, he presided over a steady decline in morale, marked by corruption, inefficiency, and rapidly widening weakness in technological advances,
especially computers. Nevertheless he was a force for political stability inside the Kremlin, maintaining his power despite his rapidly declining health after
1975.
</item 95>

<item 96>
Vuk Obradović
Vuk Obradović (April 11, 1947 in the village of Kondželj, Serbia – February 13, 2008 in Belgrade) was a Serbian general and politician. He was one of the
leaders of the Democratic Opposition of Serbia in the Bulldozer Revolution in October 2000.
</item 96>

<item 97>
Vladimir Urutchev
Vladimir Urutchev () (born 1 October 1954 in Smolyan Province) is a Bulgarian politician who serves as a Member of the European Parliament (MEP) for the GERB.
Following Bulgaria's accession to the European Union in 2007, he was elected as one of the first group of Bulgarian members of the European Parliament. He was
subsequently re-elected in 2009. Before becoming an MEP, Urutchev had worked as a nuclear engineer at the Kozloduy Nuclear Power Plant.
</item 97>

<item 98>
Ural Rakhimov
Ural Murtazovich Rakhimov (; , "Räximov Ural Mortaza ulı") (born December 13, 1961) is a Russian businessman of Bashkir ethnicity. Rakhimov is the 191st richest
man in Russia with a net worth of US$500 million as of 2011.
</item 98>

<item 99>
Kievan Rus'
In the northeast, Slavs from the Kievan region colonized the territory that later would become the Grand Duchy of Moscow by subjugating and merging with the
Finnic tribes already occupying the area. The city of Rostov, the oldest centre of the northeast, was supplanted first by Suzdal and then by the city of
Vladimir, which become the capital of Vladimir-Suzdal'. The combined principality of Vladimir-Suzdal asserted itself as a major power in Kievan Rus' in the late
12th century. In 1169 Prince Andrey Bogolyubskiy of Vladimir-Suzdal sacked the city of Kiev and took over the title of the (Великий Князь/Velikiy Knyaz/Grand
Prince or Grand Duke) to Vladimir, this way claiming the primacy in Rus'. Prince Andrey then installed his younger brother, who ruled briefly in Kiev while
Andrey continued to rule his realm from Suzdal. In 1299, in the wake of the Mongol invasion, the metropolitan moved from Kiev to the city of Vladimir and
Vladimir-Suzdal.
</item 99>

<item 100>
Slavko Šurdonja
Slavko Šurdonja (1 October 1912 in Sušak – 8 January 1943 in Belgrade) was a Croatian, Yugoslav international, football player.
</item 100>
=== END ITEM id=370d79403429c084 ===
