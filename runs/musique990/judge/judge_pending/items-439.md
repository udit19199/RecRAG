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

=== ITEM id=19799666f909204f ===
Gold sentences and facts:
Sentence 0: In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras Shevchenko.
  Fact 0.0: In late February, large public rallies took place in Kiev to protest the election laws.
  Fact 0.1: The rallies took place on the eve of the March 26 elections to the USSR Congress of People's Deputies.
  Fact 0.2: The rallies called for the resignation of Volodymyr Scherbytsky, first secretary of the Communist Party of Ukraine.
  Fact 0.3: Volodymyr Scherbytsky was lampooned as "the mastodon of stagnation."
  Fact 0.4: The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev.
  Fact 0.5: On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv.
  Fact 0.6: That memorial service marked the anniversary of the death of 19th-century Ukrainian artist and nationalist Taras Shevchenko.
Sentence 1: On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time, and the Russian tricolor was raised in its place, symbolically marking the end of the Soviet Union. The next day, December 26, 1991, the Council of Republics, the upper chamber of the Union's Supreme Soviet, issued a formal Declaration recognizing that the Soviet Union had ceased to exist as a state and subject of international law, and voted both itself and the Soviet Union out of existence (the other chamber of the Supreme Soviet, the Council of the Union, had been unable to work since December 12, 1991, when the recall of the Russian deputies left it without a quorum). The following day Yeltsin moved into Gorbachev's former office, though the Russian authorities had taken over the suite two days earlier. By December 31, 1991, the few remaining Soviet institutions that had not been taken over by Russia ceased operation, and individual republics assumed the central government's role.
  Fact 1.0: On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time.
  Fact 1.1: The Russian tricolor was raised in place of the Soviet flag, symbolically marking the end of the Soviet Union.
  Fact 1.2: On December 26, 1991, the Council of Republics, the upper chamber of the Union's Supreme Soviet, issued a formal Declaration.
  Fact 1.3: The Declaration recognized that the Soviet Union had ceased to exist as a state and subject of international law.
  Fact 1.4: The Council of Republics voted both itself and the Soviet Union out of existence.
  Fact 1.5: The Council of the Union, the other chamber of the Supreme Soviet, had been unable to work since December 12, 1991.
  Fact 1.6: The Council of the Union lost its quorum on December 12, 1991, when the recall of the Russian deputies occurred.
  Fact 1.7: Yeltsin moved into Gorbachev's former office the day after the Declaration.
  Fact 1.8: The Russian authorities had taken over that suite two days before Yeltsin moved in.
  Fact 1.9: By December 31, 1991, the few remaining Soviet institutions not taken over by Russia ceased operation.
  Fact 1.10: By December 31, 1991, individual republics assumed the central government's role.
Sentence 2: Yasyn Khamid (; born 10 January 1993 in Kharkiv, Ukraine) is a professional Ukrainian football striker of Egyptian descent who last played for Zira FK in the Azerbaijan Premier League.
  Fact 2.0: Yasyn Khamid was born on 10 January 1993 in Kharkiv, Ukraine.
  Fact 2.1: Yasyn Khamid is a professional Ukrainian football striker of Egyptian descent.
  Fact 2.2: Yasyn Khamid last played for Zira FK in the Azerbaijan Premier League.

Retrieved items:
<item 1>
Sophia (robot)
On October 11, 2017, Sophia was introduced to the United Nations with a brief conversation with the United Nations Deputy Secretary - General, Amina J.
Mohammed. On October 25, at the Future Investment Summit in Riyadh, the robot was granted Saudi Arabian citizenship, becoming the first robot ever to have a
nationality. This attracted controversy as some commentators wondered if this implied that Sophia could vote or marry, or whether a deliberate system shutdown
could be considered murder. Social media users used Sophia's citizenship to criticize Saudi Arabia's human rights record. As explained by Ali Al - Ahmed,
director of the Institute for Gulf Affairs, ``Women (in Saudi Arabia) have since committed suicide because they could n't leave the house, and Sophia is running
around (without a male guardian). Saudi law does n't allow non-Muslims to get citizenship. Did Sophia convert to Islam? What is the religion of this Sophia and
why is n't she wearing hijab? If she applied for citizenship as a human she would n't get it.
</item 1>

<item 2>
Yasyn Khamid
Khamid is product of youth team systems of UFK Kharkiv. He spent 6 years played for FC Metalurh Donetsk Reserves and Youth Team and went on loan in the
Ukrainian First League club FC Stal Alchevsk. He made his debut for FC Stal entering as a second-half substitute against FC Zirka Kirovohrad on 26 July 2014 in
Ukrainian First League.
</item 2>

<item 3>
Yasyn Khamid
Yasyn Khamid (; born 10 January 1993 in Kharkiv, Ukraine) is a professional Ukrainian football striker of Egyptian descent who last played for Zira FK in the
Azerbaijan Premier League.
</item 3>

<item 4>
Occupation of Gori
The Occupation of Gori was the military occupation of Gori and its surrounding areas by Russian military forces, which started on 13 August 2008 as part of the
Russo-Georgian War, and ended with the withdrawal of Russian units from the city on 22 August 2008.
</item 4>

<item 5>
Armenia
The TSFSR existed from 1922 to 1936, when it was divided up into three separate entities (Armenian SSR, Azerbaijan SSR, and Georgian SSR). Armenians enjoyed a
period of relative stability under Soviet rule. They received medicine, food, and other provisions from Moscow, and communist rule proved to be a soothing balm
in contrast to the turbulent final years of the Ottoman Empire. The situation was difficult for the church, which struggled under Soviet rule. After the death
of Vladimir Lenin, Joseph Stalin took the reins of power and began an era of renewed fear and terror for Armenians.
</item 5>

<item 6>
Warsaw Pact
On 25 February 1991, the Warsaw Pact was declared disbanded at a meeting of defense and foreign ministers from remaining Pact countries meeting in Hungary. On 1
July 1991, in Prague, the Czechoslovak President Václav Havel formally ended the 1955 Warsaw Treaty Organization of Friendship, Cooperation, and Mutual
Assistance and so disestablished the Warsaw Treaty after 36 years of military alliance with the USSR. In fact, the treaty was de facto disbanded in December
1989 during the violent revolution in Romania, which toppled the communist government, without military intervention form other member states. The USSR
disestablished itself in December 1991.
</item 6>

<item 7>
Sevastopol International Airport
The airfield was first constructed in June 1941, during the third year of World War II. Initially it housed a military fighter aviation unit. Constructed
without a hardened runway, after the war the airfield received a concrete runway, but remained exclusively in use by the military. During the second half of the
1980s, after Mikhail Gorbachev came to power, the airfield was significantly increased and improved, as the airfield was to be used by him when travelling to
the presidential dacha on the southern coast of the Crimea, near the cape of Foros. Subsequently, it was also allowed to use the airfield for civilian purposes.
</item 7>

<item 8>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 8>

<item 9>
Soviet Union–United States relations
The relations between the United States of America and the Union of Soviet Socialist Republics (1922 -- 1991) succeeded the previous relations from 1776 to 1917
and predate today's relations that began in 1992. Full diplomatic relations between the two countries were established late due to mutual hostility. During
World War II, the two countries were briefly allies. At the end of the war, the first signs of post-war mistrust and hostility began to appear between the two
countries, escalating into the Cold War; a period of tense hostile relations, with periods of détente.
</item 9>

<item 10>
Uzbekistan
Following 11 September 2001 terrorist attacks in the U.S., Uzbekistan approved the U.S. Central Command's request for access to an air base, the Karshi-Khanabad
airfield, in southern Uzbekistan. However, Uzbekistan demanded that the U.S. withdraw from the airbases after the Andijan massacre and the U.S. reaction to this
massacre. The last US troops left Uzbekistan in November 2005.
</item 10>

<item 11>
Azerbaijan People's Government
The Firqah-i Dimukrat, or Azerbaijani Democratic Party (ADP), publicly announced its formation in Tabriz on September 3, 1945 by a group of veteran communists
headed by Ja'far Pishevari. After the announcement, the communist, Soviet-supported Tudeh party dissolved its Azerbaijan chapter and ordered its members to join
ADP. ADP expanded throughout Iranian Azerbaijan, and initiated a local coup d'état with help from Soviet army, who prevented the Iranian army from intervening.
During the first week of September 1945, the Azerbaijani Democratic Party, led by Ja'far Pishevari, a long-time leader of the revolutionary movement in Gilan,
declared itself to be in control of Iranian Azerbaijan, promised liberal democratic reforms, and disbanded the local branch of Tudeh. Later in September 1945,
at its first congress, the Azerbaijani Democratic Party authorized the formation of a peasant's militia.
</item 11>

<item 12>
Dissolution of the Soviet Union
On September 30, 1989, thousands of Belorussians, denouncing local leaders, marched through Minsk to demand additional cleanup of the 1986 Chernobyl disaster
site in Ukraine. Up to 15,000 protesters wearing armbands bearing radioactivity symbols and carrying the banned red-and-white Belorussian national flag filed
through torrential rain in defiance of a ban by local authorities. Later, they gathered in the city center near the government's headquarters, where speakers
demanded resignation of Yefrem Sokolov, the republic's Communist Party leader, and called for the evacuation of half a million people from the contaminated
zones.
</item 12>

<item 13>
John Kerry
On April 22, 1971, Kerry appeared before a U.S. Senate committee hearing on proposals relating to ending the war. The day after this testimony, Kerry
participated in a demonstration with thousands of other veterans in which he and other Vietnam War veterans threw their medals and service ribbons over a fence
erected at the front steps of the United States Capitol building to dramatize their opposition to the war. Jack Smith, a Marine, read a statement explaining why
the veterans were returning their military awards to the government. For more than two hours, almost 1000 angry veterans tossed their medals, ribbons, hats,
jackets, and military papers over the fence. Each veteran gave his or her name, hometown, branch of service and a statement. Kerry threw some of his own
decorations and awards as well as some given to him by other veterans to throw. As Kerry threw his decorations over the fence, his statement was: "I'm not doing
this for any violent reasons, but for peace and justice, and to try and make this country wake up once and for all."
</item 13>

<item 14>
Dissolution of the Soviet Union
This liberalization, however, fostered nationalist movements and ethnic disputes within the Soviet Union. It also led indirectly to the revolutions of 1989, in
which Soviet-imposed communist regimes of the Warsaw Pact were peacefully toppled (Romania excepted), which in turn increased pressure on Gorbachev to introduce
greater democracy and autonomy for the Soviet Union's constituent republics. Under Gorbachev's leadership, the Communist Party of the Soviet Union in 1989
introduced limited competitive elections to a new central legislature, the Congress of People's Deputies (although the ban on other political parties was not
lifted until 1990).
</item 14>

<item 15>
Dissolution of the Soviet Union
In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's
Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of
stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people
participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras
Shevchenko.
</item 15>

<item 16>
Caucasus Governorate
Caucasus Governorate (, "Kavkazskaya guberniya") was an administrative division (a "guberniya") of the Russian Empire, which existed from 1802 until 1822. Its
seat was located in Georgiyevsk. The governorate was located in the south of the European part of the Russian Empire. In 1822, the governorate was abolished and
transformed into Caucasus Oblast, with the administrative center in Stavropol.
</item 16>

<item 17>
KVN
For more than 20 years TV broadcasts of KVN games receive the highest ratings in Russia. The popularity of the game is so high that even politicians use it as
an opportunity to gain extra points, Boris Yeltsin, Vladimir Putin and Dmitry Medvedev attended games played before the elections. The game of KVN helps in
interstate relationships. The CIS–Israel game broadcast on September 19, 1992 helped in warming up relationships between the two countries (mostly on Russia's
side). KVN became part of the culture, illustrated by the fact that it became a game of choice in Russian-speaking communities around the globe.
</item 17>

<item 18>
Josip Broz Tito
Tito's visits to the United States avoided most of the Northeast due to large minorities of Yugoslav emigrants bitter about communism in Yugoslavia. Security
for the state visits was usually high to keep him away from protesters, who would frequently burn the Yugoslav flag. During a visit to the United Nations in the
late 1970s emigrants shouted "Tito murderer" outside his New York hotel, for which he protested to United States authorities.
</item 18>

<item 19>
Josip Broz Tito
In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April
1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to
respond to a similar invasion of Yugoslavia.
</item 19>

<item 20>
Yosyf Zisels
He was a member of the Ukrainian Helsinki group (UHG), involved in the samizdat movement, human rights activist, prominent activist in the Jewish movement in
Ukraine, and a political prisoner.
</item 20>

<item 21>
Nanjing
Both the Qing viceroy and the Taiping king resided in buildings that would later be known as the Presidential Palace. When Qing forces led by Zeng Guofan retook
the city in 1864, a massive slaughter occurred in the city with over 100,000 estimated to have committed suicide or fought to the death. Since the Taiping
Rebellion began, Qing forces allowed no rebels speaking its dialect to surrender. This policy of mass murder of civilians occurred in Nanjing.
</item 21>

<item 22>
Kremlin Senate
The Kremlin Senate () is a building within the grounds of the Moscow Kremlin in Russia. Initially constructed from 1776 to 1787, it originally housed the Moscow
branch of the Governing Senate, the highest judiciary and legislative office of Imperial Russia. Currently, it houses the Russian presidential administration
and is a highly secured and restricted area closed to the public. At present, only the southern corner façade, opposite the Tsar Cannon can be viewed.
</item 22>

<item 23>
List of leaders of the Soviet Union
Under the 1977 Constitution of the Union of Soviet Socialist Republics (USSR), the Chairman of the Council of Ministers was the head of government and the
Chairman of the Presidium of the Supreme Soviet was the head of state. The office of the Chairman of the Council of Ministers was comparable to a prime minister
in the First World, whereas the office of the Chairman of the Presidium was comparable to a president in the First World. In the Soviet Union's seventy - year
history there was no official leader of the Soviet Union office, but during most of that era there was a de facto top leader who usually led the country through
the office of the Premier or the office of the General Secretary of the Communist Party of the Soviet Union (CPSU). In the ideology of Vladimir Lenin the head
of the Soviet state was a collegiate body of the vanguard party (see What Is to Be Done?).
</item 23>

<item 24>
Ar-Namys
Ar-Namys (, meaning "Dignity") is a political party in Kyrgyzstan founded on July 9, 1999 by former Prime Minister Felix Kulov. The party quickly became the
nation's leading opposition party but was barred from the 2000 parliamentary elections. However, since the party was barred its members formed a bloc with the
Democratic Movement of Kyrgyzstan. With Kulov serving time for criminal charges, the party's members worked over the next years to both clear his name and
establish a broad opposition coalition.
</item 24>

<item 25>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 25>

<item 26>
2008 Summer Olympics torch relay
Thailand: The April 18 relay through Bangkok was the Olympic flame's first visit to Thailand. The relay covered just over 10 km, and included Bangkok's
Chinatown. The torch was carried past Democracy Monument, Chitralada Palace and a number of other city landmarks. M.R. Narisa Chakrabongse, Green World
Foundation (GWF) chairwoman, withdrew from the torch-running ceremony, protesting against China's actions in Tibet. Several hundred protesters were present,
along with Olympic supporters. Thai authorities threatened to arrest foreign protesters and ban them from future entry into Thailand. A coalition of Thai human
rights groups announced that it would organise a "small demonstration" during the relay, and several hundred people did indeed take part in protests, facing
Beijing supporters. Intended torchbearer Mom Rajawongse Narissara Chakrabongse boycotted the relay, to protest against China's actions in Tibet. In Bangkok,
students told the media that the Chinese Embassy provided them with transportation and gave them shirts to wear.
</item 26>

<item 27>
Zhdanov Doctrine
The Zhdanov Doctrine (also called Zhdanovism or Zhdanovshchina; ) was a Soviet cultural doctrine developed by Central Committee secretary Andrei Zhdanov in
1946. It proposed that the world was divided into two camps: the "imperialistic", headed by the United States; and "democratic", headed by the Soviet Union. The
main principle of the Zhdanov doctrine was often summarized by the phrase "The only conflict that is possible in Soviet culture is the conflict between good and
best". Zhdanovism soon became a Soviet cultural policy, meaning that Soviet artists, writers and intelligentsia in general had to conform to the party line in
their creative works. Under this policy, artists who failed to comply with the government's wishes risked persecution. The policy remained in effect until the
death of Joseph Stalin in 1953.
</item 27>

<item 28>
Myanmar
For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the
world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human
rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government
was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the
government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and
has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya
minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military
rule.
</item 28>

<item 29>
Stozhary
Festival Stozhary is the international actors film festival which takes place in Kiev, Ukraine. The name of the festival is an Old Slavonic counterpart for the
asterism of Pleiades. In the mythology of ancient Greece Pleiads were the 7 beautiful daughters of the Titan Atlas and the sea-nymph Pleione. Turned into 7
birds by Zeus they later became 7 bright stars, which formed beautiful constellation.
</item 29>

<item 30>
Kievan Rus'
In the northeast, Slavs from the Kievan region colonized the territory that later would become the Grand Duchy of Moscow by subjugating and merging with the
Finnic tribes already occupying the area. The city of Rostov, the oldest centre of the northeast, was supplanted first by Suzdal and then by the city of
Vladimir, which become the capital of Vladimir-Suzdal'. The combined principality of Vladimir-Suzdal asserted itself as a major power in Kievan Rus' in the late
12th century. In 1169 Prince Andrey Bogolyubskiy of Vladimir-Suzdal sacked the city of Kiev and took over the title of the (Великий Князь/Velikiy Knyaz/Grand
Prince or Grand Duke) to Vladimir, this way claiming the primacy in Rus'. Prince Andrey then installed his younger brother, who ruled briefly in Kiev while
Andrey continued to rule his realm from Suzdal. In 1299, in the wake of the Mongol invasion, the metropolitan moved from Kiev to the city of Vladimir and
Vladimir-Suzdal.
</item 30>

<item 31>
Iran
On November 4, 1979, a group of students seized the United States Embassy and took the embassy with 52 personnel and citizens hostage, after the United States
refused to return Mohammad Reza Pahlavi to Iran to face trial in the court of the new regime. Attempts by the Jimmy Carter administration to negotiate for the
release of the hostages, and a failed rescue attempt, helped force Carter out of office and brought Ronald Reagan to power. On Jimmy Carter's final day in
office, the last hostages were finally set free as a result of the Algiers Accords.
</item 31>

<item 32>
Josip Broz Tito
In 1934 the Zagreb Provincial Committee sent Tito to Vienna where all the Central Committee of the Communist Party of Yugoslavia had sought refuge. He was
appointed to the Committee and started to appoint allies to him, among them Edvard Kardelj, Milovan Đilas, Aleksandar Ranković and Boris Kidrič. In 1935, Tito
travelled to the Soviet Union, working for a year in the Balkans section of Comintern. He was a member of the Soviet Communist Party and the Soviet secret
police (NKVD). Tito was also involved in recruiting for the Dimitrov Battalion, a group of volunteers serving in the Spanish Civil War. In 1936, the Comintern
sent "Comrade Walter" (i.e. Tito) back to Yugoslavia to purge the Communist Party there. In 1937, Stalin had the Secretary-General of the CPY, Milan Gorkić,
murdered in Moscow. Subsequently Tito was appointed Secretary-General of the still-outlawed CPY.
</item 32>

<item 33>
Oleg Petrovich Orlov
Oleg Petrovich Orlov (born April 4, 1953 in Moscow) is a biologist, participator in post-soviet human rights movements in Russia, chairman of the Board of Human
Rights Center “Memorial,” executive board member of the Center's International, Historic-Educational Society. From 2004-2006 was in the President of the Russian
Federation's council for the development of civil society and human rights institutions. Laureate of the “For Freedom of Thought” award, given in honor of
Andrei Sakharov (2009). Member of the federal political council movement “Solidarity.”
</item 33>

<item 34>
Myanmar
The impact of the post-election reforms has been observed in numerous areas, including ASEAN's approval of Myanmar's bid for the position of ASEAN chair in
2014; the visit by United States Secretary of State Hillary Clinton in December 2011 for the encouragement of further progress, which was the first visit by a
Secretary of State in more than fifty years, during which Clinton met with the Burmese president and former military commander Thein Sein, as well as opposition
leader Aung San Suu Kyi; and the participation of Aung San Suu Kyi's National League for Democracy (NLD) party in the 2012 by-elections, facilitated by the
government's abolition of the laws that previously barred the NLD. As of July 2013, about 100 political prisoners remain imprisoned, while conflict between the
Burmese Army and local insurgent groups continues.
</item 34>

<item 35>
Soviet calendar
While the Gregorian calendar was implemented in Soviet Russia in February 1918 by dropping the Julian dates of 1 -- 13 February 1918 pursuant to a Sovnarkom
decree, the Soviet calendar added five - and six - day work weeks between 1929 and 1940. Although the traditional seven - day week was still recognized, a day
of rest on Sunday was replaced by one day of rest in each work week. Many sources erroneously state that the weeks were organized into 30 - day months from
Roman calendar.
</item 35>

<item 36>
Ravil Aryapov
Ravil Velimukhamedovich Aryapov (; born February 1, 1948 in Stavropol, now Tolyatti) is a Russian professional football coach and a former player. As of July
2009, he is an assistant coach with the reserve team of FC Krylia Sovetov Samara.
</item 36>

<item 37>
Warsaw Pact
In July 1963 the Mongolian People's Republic asked to join the Warsaw Pact under Article 9 of the treaty. For this purpose a special protocol should have been
taken since the text of the treaty applied only to Europe. Due to the emerging Sino-Soviet split, Mongolia remained on observer status. Soviet stationing troops
were agreed to stay in Mongolia from 1966.
</item 37>

<item 38>
Azerbaijan People's Government
This militia started a bloodless coup on November 18, 1945 and by November 21, 1945 they had captured all remaining government posts in the province, and
Iranian Azerbaijan "became an autonomous republic under the direction of a 39-member national executive committee".  The reality of the power seems to have been
exercised by Mohammed Biriya, the Minister of Propaganda and head of the local secret police.At the same time, the US was steadily increasing its military
assistance to the Iranian government. Under pressure by the Western powers, the Soviet Union revoked its support of the newly created state and the Iranian
military succeeded in re-establishing Iranian rule in November 1946. According to Tadeusz Swietochowski:
</item 38>

<item 39>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 39>

<item 40>
Olga Kuragina
She competed for the USSR in the 1980 Summer Olympics held in Moscow, in the Pentathlon where she won the bronze medal behind team mates Nadezhda Tkachenko and
Olga Rukavishnikova for a Soviet clean sweep in the last Olympic pentathlon competition, after 1980 the women competed in the heptathlon event instead.
</item 40>

<item 41>
Russia
Judiciary: The Constitutional Court, Supreme Court and lower federal courts, whose judges are appointed by the Federation Council on the recommendation of the
President, interpret laws and can overturn laws they deem unconstitutional.The president is elected by popular vote for a six-year term (eligible for a second
term, but not for a third consecutive term). Ministries of the government are composed of the Premier and his deputies, ministers, and selected other
individuals; all are appointed by the President on the recommendation of the Prime Minister (whereas the appointment of the latter requires the consent of the
State Duma). Leading political parties in Russia include United Russia, the Communist Party, the Liberal Democratic Party, and A Just Russia. In 2017, Russia
was ranked as 135th of 167 countries in the Democracy Index, compiled by The Economist Intelligence Unit, while the World Justice Project, as of 2014, ranked
Russia 80th of 99 countries surveyed in terms of rule of law.
</item 41>

<item 42>
Anatoly Chubais
Anatoly Borisovich Chubais (; born 16 June 1955) is a Russian politician and businessman of Russian and Jewish origin who was responsible for privatization in
Russia as an influential member of Boris Yeltsin's administration in the early 1990s. During this period, he was a key figure in introducing market economy and
the principles of private ownership to Russia after the fall of the Soviet Union.
</item 42>

<item 43>
Crimean War
For over 200 years, Russia had been expanding southwards across the sparsely populated "Wild Fields" toward the warm water ports of the Black Sea that did not
freeze over like the handful of other ports available in the north. The goal was to promote year-round trade and a year-round navy.:11 Pursuit of this goal
brought the emerging Russian state into conflict with the Ukrainian Cossacks and then with the Tatars of the Crimean Khanate and Circassians. When Russia
conquered these groups and gained possession of southern Ukraine, known as New Russia during Russian imperial times, the Ottoman Empire lost its buffer zone
against Russian expansion, and Russia and the Ottoman Empire fell into direct conflict. The conflict with the Ottoman Empire also presented a religious issue of
importance, as Russia saw itself as the protector of Orthodox Christians, many of whom lived under Ottoman control and were treated as second-class citizens.(ch
1)
</item 43>

<item 44>
Imperialism
Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued
that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued
that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in
action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai,
considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
</item 44>

<item 45>
Muammar Gaddafi
The son of an impoverished Bedouin goat herder, Gaddafi became involved in politics while at school in Sabha, subsequently enrolling in the Royal Military
Academy, Benghazi. Founding a revolutionary cell within the military, in 1969 they seized power from the absolute monarchy of King Idris in a bloodless coup.
Becoming Chairman of the governing Revolutionary Command Council (RCC), Gaddafi abolished the monarchy and proclaimed the Republic. Ruling by decree, he
implemented measures to remove what he viewed as foreign imperialist influence from Libya, and strengthened ties to Arab nationalist governments. Intent on
pushing Libya towards "Islamic socialism", he introduced sharia as the basis for the legal system and nationalized the oil industry, using the increased
revenues to bolster the military, implement social programs and fund revolutionary militants across the world. In 1973 he initiated a "Popular Revolution" with
the formation of General People's Committees (GPCs), purported to be a system of direct democracy, but retained personal control over major decisions. He
outlined his Third International Theory that year, publishing these ideas in The Green Book.
</item 45>

<item 46>
Warsaw Pact
In 1956, following the declaration of the Imre Nagy government of withdrawal of Hungary from the Warsaw Pact, Soviet troops entered the country and removed the
government. Soviet forces crushed the nationwide revolt, leading to the death of an estimated 2,500 Hungarian citizens.
</item 46>

<item 47>
Rostov
Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake
Nero, northeast of Moscow. Population:
</item 47>

<item 48>
Kazakhstan at the Olympics
Kazakhstan first participated at the Olympic Games as an independent nation in 1994, and has sent athletes to compete in every Games since then. Prior to the
dissolution of the Soviet Union, Kazakh athletes competed as part of the Soviet Union at the Olympics, and were also part of the Unified Team in 1992.
</item 48>

<item 49>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 49>

<item 50>
Yaroslavl
Yaroslavl () is a city and the administrative center of Yaroslavl Oblast, Russia, located northeast of Moscow. The historic part of the city, a World Heritage
Site, is located at the confluence of the Volga and the Kotorosl Rivers. It is one of the Golden Ring cities, a group of historic cities northeast of Moscow
that have played an important role in Russian history. In 2010, the city had a population of 591,486.
</item 50>

<item 51>
1973 oil crisis
On October 6, 1973, Syria and Egypt, with support from other Arab nations, launched a surprise attack on Israel, on Yom Kippur. This renewal of hostilities in
the Arab–Israeli conflict released the underlying economic pressure on oil prices. At the time, Iran was the world's second-largest oil exporter and a close US
ally. Weeks later, the Shah of Iran said in an interview: "Of course [the price of oil] is going to rise... Certainly! And how!... You've [Western nations]
increased the price of the wheat you sell us by 300 percent, and the same for sugar and cement... You buy our crude oil and sell it back to us, refined as
petrochemicals, at a hundred times the price you've paid us... It's only fair that, from now on, you should pay more for oil. Let's say ten times more."
</item 51>

<item 52>
Abdullah Mahmoud al-Khalidi
Abdullah Mahmoud al-Khalidi () was a Syrian Armed Forces major general who has been described as "one of Syria's foremost experts in aviation". He was allegedly
assassinated by the opposition on 30 October 2012 in the Rukn-Eddin neighborhood of Damascus, after leaving his car. Opposition activists denied this report and
claimed that the Syrian government was behind the assassination because al-Khalidi planned to defect.
</item 52>

<item 53>
Leonid Brezhnev
Leonid Ilyich Brezhnev (; Russian: Леони́д Ильи́ч Бре́жнев, IPA: [lʲɪɐˈnʲid ɪˈlʲjidʑ ˈbrʲeʐnʲɪf] (listen); Ukrainian: Леоні́д Іллі́ч Бре́жнєв, 19 December 1906
(O.S. 6 December) – 10 November 1982) was a Soviet politician. The fifth leader of the Soviet Union, he was General Secretary of the Central Committee of the
governing Communist Party of the Soviet Union (CPSU) from 1964 until his death in 1982. Ideologically, he was a Marxist-Leninist. He presided over the Soviet
Union's greatest involvement in world affairs, including détente with the West. But he also increasingly confronted the Sino-Soviet split, which divided and
weakened communist parties across the world.
</item 53>

<item 54>
Russian Soviet Federative Socialist Republic
On April 17, 1946, the Kaliningrad Oblast — the northern portion of the former German province of East Prussia—was annexed by the Soviet Union and made part of
the Russian SFSR.
</item 54>

<item 55>
Natalia Morar
Natalia Morar (, ; born 12 January 1984 in Kotovsk, Moldavian SSR) is a Moldovan investigative journalist for the Russian magazine "New Times". She was a
permanent resident of Russia until she was expelled in December 2007, presumably for exposing corruption in Russia. Born in Moldova, she moved to Russia in 2002
to study sociology at the Moscow State University, which she graduated in 2007. Morar applied for Russian citizenship, which she was supposed to get in April
2008, but the citizenship was denied citing national security reasons.
</item 55>

<item 56>
Vladimir-Suzdal
Vladimir-Suzdal (, "Vladimirsko-Suzdal'skaya"), also Vladimir-Suzdalian Rus' formally known as the Grand Duchy of Vladimir (1157–1331) (,
"Vladimiro-Suzdal'skoye knyazhestvo"; ), was one of the major principalities that succeeded Kievan Rus' in the late 12th century, centered in
Vladimir-on-Klyazma. With time the principality grew into a grand duchy divided into several smaller principalities. After being conquered by the Mongol Empire,
the principality became a self-governed state headed by its own nobility. A governorship of principality, however, was prescribed by a Khan declaration (jarlig)
issued from the Golden Horde to a noble family of any of smaller principalities.
</item 56>

<item 57>
Media in Pristina
Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of
their time in political debates,advertisements and political parties programs.
</item 57>

<item 58>
Yakov Chubin
Yakov Chubin also known as Yakov Shub (Mstsislaw, Mogilyov Governorate, 1893 – Moscow, November 1956) served as the seventh General Secretary of the Communist
Party of the Turkmen SSR.
</item 58>

<item 59>
History of Latvia
Seven months later, the Soviet foreign minister Vyacheslav Molotov accused the Baltic states of conspiracy against the Soviet Union. On June 16, 1940,
threatening an invasion, Soviet Union issued an ultimatum demanding that the government be replaced and that an unlimited number of Soviet troops be admitted.
Knowing that the Red Army had entered Lithuania a day before, that its troops were massed along the eastern border and mindful of the Soviet military bases in
Western Latvia, the government acceded to the demands, and Soviet troops occupied the country on June 17. Staged elections were held July 14 -- 15, 1940, whose
results were announced in Moscow 12 hours before the polls closed; Soviet documents show the election results were forged. The newly elected ``People's Assembly
''declared Latvia a Socialist Soviet Republic and applied for admission into the Soviet Union on July 21. Latvia was incorporated into the Soviet Union on
August 5, 1940. Latvian diplomatic service continued to function in exile while the republic was under the Soviet control.
</item 59>

<item 60>
Vadim Spiridonov
Vadim Semyonovich Spiridonov (; 14 October 1944 – 7 December 1989) was a Soviet film actor, film director. Honored Artist of the RSFSR (1984). Winner of the
State Prize of the USSR (1979), Winner of the Lenin Komsomol Prize (1980).
</item 60>

<item 61>
Tolyatti
The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing
location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving
secretary of the Italian Communist Party).
</item 61>

<item 62>
Tiananmen Incident
The Tiananmen Incident took place on 5 April 1976, at Tiananmen Square in Beijing, China. The incident occurred on the traditional day of mourning, the Qingming
Festival, after the Nanjing Incident, and was triggered by the death of Premier Zhou Enlai earlier that year. Some people strongly disapproved of the removal of
the displays of mourning, and began gathering in the Square to protest against the central authorities, then largely under the auspices of the Gang of Four, who
ordered the Square to be cleared.
</item 62>

<item 63>
Gamal Abdel Nasser
Following Syria's secession, Nasser grew concerned with Amer's inability to train and modernize the army, and with the state within a state Amer had created in
the military command and intelligence apparatus. In late 1961, Nasser established the Presidential Council and decreed it the authority to approve all senior
military appointments, instead of leaving this responsibility solely to Amer. Moreover, he instructed that the primary criterion for promotion should be merit
and not personal loyalties. Nasser retracted the initiative after Amer's allies in the officers corps threatened to mobilize against him.
</item 63>

<item 64>
Palace of the Soviets
The Palace of the Soviets (, "Dvorets Sovetov") was a project to construct an administrative center and a congress hall in Moscow, Russian SFSR, Soviet Union
(present-day Russian Federation) near the Kremlin, on the site of the demolished Cathedral of Christ the Saviour. The architectural contest for the Palace of
the Soviets (1931–1933) was won by Boris Iofan's neoclassical concept, subsequently revised by Iofan, Vladimir Shchuko and Vladimir Gelfreikh into a skyscraper.
If built, it would have become the world's tallest structure of its time. Construction started in 1937, and was terminated by the German invasion in 1941. In
1941–1942, its steel frame was disassembled for use in fortifications and bridges. Construction was never resumed. In 1958, the foundations of the Palace were
converted into what would become the world's largest open-air swimming pool, the Moskva Pool. The Cathedral was rebuilt in 1995–2000.
</item 64>

<item 65>
Leonid Brezhnev
In domestic affairs, he presided over a steady decline in morale, marked by corruption, inefficiency, and rapidly widening weakness in technological advances,
especially computers. Nevertheless he was a force for political stability inside the Kremlin, maintaining his power despite his rapidly declining health after
1975.
</item 65>

<item 66>
Dissolution of the Soviet Union
On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time, and the Russian
tricolor was raised in its place, symbolically marking the end of the Soviet Union. The next day, December 26, 1991, the Council of Republics, the upper chamber
of the Union's Supreme Soviet, issued a formal Declaration recognizing that the Soviet Union had ceased to exist as a state and subject of international law,
and voted both itself and the Soviet Union out of existence (the other chamber of the Supreme Soviet, the Council of the Union, had been unable to work since
December 12, 1991, when the recall of the Russian deputies left it without a quorum). The following day Yeltsin moved into Gorbachev's former office, though the
Russian authorities had taken over the suite two days earlier. By December 31, 1991, the few remaining Soviet institutions that had not been taken over by
Russia ceased operation, and individual republics assumed the central government's role.
</item 66>

<item 67>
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
</item 67>

<item 68>
Kazakhstan
The steppe is characterised by large areas of grasslands and sandy regions. Major seas, lakes and rivers include the Aral Sea, Lake Balkhash and Lake Zaysan,
the Charyn River and gorge and the Ili, Irtysh, Ishim, Ural and Syr Darya rivers.
</item 68>

<item 69>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 69>

<item 70>
Communism in Korea
Alexandra Kim, a Korean who lived in Russia, is sometimes credited as the first Korean communist. She had joined the Bolsheviks in 1916. In 1917, Vladimir Lenin
sent her to Siberia to mobilize Koreans there against the counter-revolutionary forces and the Allied Expeditionary Forces. In Khabarovsk Kim was in charge of
external affairs at the Far - Eastern Department of the Party. There she met with Yi Dong - Wi, Kim Rip and other Korean independence fighters. Together they
founded the Korean People's Socialist Party, the first Korean communist party on June 28, 1918.
</item 70>

<item 71>
Oleg Lomakin
Oleg Leonidovich Lomakin (; August 29, 1924, Krasny Kholm, Tver Province, USSR – March 25, 2010, Saint Petersburg, Russian Federation) was a Russian Soviet
realist painter, Honored Artist of the RSFSR, who lived and worked in Saint Petersburg (former Leningrad). He was regarded as one of the major representatives
of the Leningrad school of painting.
</item 71>

<item 72>
Muammar Gaddafi
Rising numbers of reformist technocrats attained positions in the country's governance; best known was Gaddafi's son and heir apparent Saif al-Islam Gaddafi,
who was openly critical of Libya's human rights record. He led a group who proposed the drafting of the new constitution, although it was never adopted, and in
October 2009 was appointed to head the PSLC. Involved in encouraging tourism, Saif founded several privately run media channels in 2008, but after criticising
the government they were nationalised in 2009. In October 2010, Gaddafi apologized to African leaders on behalf of Arab nations for their involvement in the
African slave trade.
</item 72>

<item 73>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 73>

<item 74>
Federalism
The post-Imperial nature of Russian subdivision of government changed towards a generally autonomous model which began with the establishment of the USSR (of
which Russia was governed as part). It was liberalized in the aftermath of the Soviet Union, with the reforms under Boris Yeltsin preserving much of the Soviet
structure while applying increasingly liberal reforms to the governance of the constituent republics and subjects (while also coming into conflict with Chechen
secessionist rebels during the Chechen War). Some of the reforms under Yeltsin were scaled back by Vladimir Putin.
</item 74>

<item 75>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 75>

<item 76>
Gamal Abdel Nasser
During the presidential referendum in Egypt, Nasser was re-elected to a second term as UAR president and took his oath on 25 March 1965. He was the only
candidate for the position, with virtually all of his political opponents forbidden by law from running for office, and his fellow party members reduced to mere
followers. That same year, Nasser had the Muslim Brotherhood chief ideologue Sayyed Qutb imprisoned. Qutb was charged and found guilty by the court of plotting
to assassinate Nasser, and was executed in 1966. Beginning in 1966, as Egypt's economy slowed and government debt became increasingly burdensome, Nasser began
to ease state control over the private sector, encouraging state-owned bank loans to private business and introducing incentives to increase exports. During the
60's, the Egyptian economy went from sluggishness to the verge of collapse, the society became less free, and Nasser's appeal waned considerably.
</item 76>

<item 77>
2008 Summer Olympics torch relay
Xinhua and CCTV quoted relay spectators who condemned the protests, to a greater extent than most Western media, but did not quote any alternate viewpoints,
providing no coverage of support for the protests by some ordinary citizens in Western countries. It quoted athletes who expressed pride at taking part in the
relays, to a greater extent than Western media, but not those who, like Marie-José Pérec, expressed understanding and support for the protestors. The Beijing
Organising Committee for the Games mentioned the "smiling faces of the elderly, children and the artists on the streets", of cheering and supportive Londoners.
Xinhua said that protesters were "radicals" who "trampled human rights" and whose activities were condemned by "the people of the world who cordially love the
Olympic spirit".
</item 77>

<item 78>
Georgian Soviet Socialist Republic
Georgia, formally the Georgian Soviet Socialist Republic (Georgian SSR; ; ), was one of the republics of the Soviet Union from its inception in 1922 to its
breakup in 1991. Coterminous with the present-day republic of Georgia, it was based on the traditional territory of Georgia, which had existed as a series of
independent states in the Caucasus prior to annexation by the Russian Empire in 1801. Independent again as the Democratic Republic of Georgia in 1918, it was
annexed by Soviet forces, who invaded it in 1921. The Georgian SSR was subsequently formed, though from 1922 until 1936 it was a part of the Transcaucasian
Socialist Federative Soviet Republic, which existed as a union republic within the USSR. From November 18, 1989, the Georgian SSR declared its sovereignty over
Soviet laws. The republic was renamed the Republic of Georgia on November 14, 1990, and subsequently became independent before the dissolution of the Soviet
Union on April 9, 1991, whereupon each former SSR became a sovereign state.
</item 78>

<item 79>
Modern history
The Russian Civil War was a multi-party war that occurred within the former Russian Empire after the Russian provisional government collapsed and the Soviets
under the domination of the Bolshevik party assumed power, first in Petrograd (St. Petersburg) and then in other places. In the wake of the October Revolution,
the old Russian Imperial Army had been demobilized; the volunteer-based Red Guard was the Bolsheviks' main military force, augmented by an armed military
component of the Cheka, the Bolshevik state security apparatus. There was an instituted mandatory conscription of the rural peasantry into the Red Army.
Opposition of rural Russians to Red Army conscription units was overcome by taking hostages and shooting them when necessary in order to force compliance.
Former Tsarist officers were utilized as "military specialists" (voenspetsy), taking their families hostage in order to ensure loyalty. At the start of the war,
three-fourths of the Red Army officer corps was composed of former Tsarist officers. By its end, 83% of all Red Army divisional and corps commanders were
ex-Tsarist soldiers.
</item 79>

<item 80>
History of Central Asia
With the collapse of the Soviet Union in 1991, five Central Asian countries gained independence -- Kazakhstan, Uzbekistan, Turkmenistan, Kyrgyzstan, and
Tajikistan. In all of the new states, former Communist Party officials retained power as local strongmen.
</item 80>

<item 81>
Russian Soviet Federative Socialist Republic
The Russian SFSR was controlled by the Communist Party of the Soviet Union, until the abortive 1991 August coup, which prompted President Yeltsin to suspend the
recently created Communist Party of the Russian Soviet Federative Socialist Republic.
</item 81>

<item 82>
Hainan Island incident
The EP-3 was operating about away from the PRC island province of Hainan, and about away from the Chinese military installation in the Paracel Islands, when it
was intercepted by two J-8 fighters. A collision between the EP-3 and one of the J-8s caused the death of a PRC pilot, and the EP-3 was forced to make an
emergency landing on Hainan. The 24 crew members were detained and interrogated by the Chinese authorities until a statement was delivered by the United States
government regarding the incident. The exact phrasing of this document was intentionally ambiguous and allowed both countries to save face while defusing a
potentially volatile situation between militarily strong regional states.
</item 82>

<item 83>
Tashtagolsky District
Tashtagolsky District () is an administrative district (raion), one of the nineteen in Kemerovo Oblast, Russia. As a municipal division, it is incorporated as
Tashtagolsky Municipal District. It is located in the south of the oblast. The area of the district is . Its administrative center is the town of Tashtagol
(which is not administratively a part of the district). Population: 34,545 (2002 Census);
</item 83>

<item 84>
Nikita Belykh
Nikita Belykh was born on June 13, 1975. He graduated from Perm State University. In 1998 he became vice president of the Perm Financial-Industrial Group. In
2001 Belykh was first elected to the Legislative Assembly of the Perm Oblast, where he became chairman of the committee on economic policy and taxation.
</item 84>

<item 85>
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 85>

<item 86>
Russia and the American Revolution
The Russian Empire's role in the American Revolutionary War was part of a global conflict of colonial supremacy between the Thirteen Colonies and the Kingdom of
Great Britain. Prior to the onset of the war, the Russian Empire had already begun exploration along North America's west coast; and, the year following the
combat's conclusion, the Eurasian empire established its first colony in Alaska. Although the Russian Empire did not directly send troops or supplies to the
colonies or British Empire during the war, it responded to the Declaration of Independence, played a role in international diplomacy, and contributed to the
lasting legacy of the American Revolution abroad.
</item 86>

<item 87>
Estonia
In 1989, during the "Singing Revolution", in a landmark demonstration for more independence, more than two million people formed a human chain stretching
through Lithuania, Latvia and Estonia, called the Baltic Way. All three nations had similar experiences of occupation and similar aspirations for regaining
independence. The Estonian Sovereignty Declaration was issued on 16 November 1988. On 20 August 1991, Estonia declared formal independence during the Soviet
military coup attempt in Moscow, reconstituting the pre-1940 state. The Soviet Union recognised the independence of Estonia on 6 September 1991. The first
country to diplomatically recognise Estonia's reclaimed independence was Iceland. The last units of the Russian army left on 31 August 1994.
</item 87>

<item 88>
Guinea-Bissau
On the evening of 12 April 2012, members of the country's military staged a coup d'état and arrested the interim president and a leading presidential candidate.
Former vice chief of staff, General Mamadu Ture Kuruma, assumed control of the country in the transitional period and started negotiations with opposition
parties.
</item 88>

<item 89>
Vitaliy Kononov
Vitaly Mykolayovych Kononov (; born 2 April 1950 in Kobuleti, Adjara) was a candidate in the 2004 Ukrainian presidential election, nominated by the Green Party
of Ukraine, which he then chaired. He was a national deputy of Ukraine, and been concerned with issues such as youth politics, physical training and sport.
Since 1999, he has been a member of the Board of Ukrainian-wide union of democratic forces "Consent". He was also a presidential candidate in 1999, receiving
0.29% of the votes and finished 11th of 13 candidates.
</item 89>

<item 90>
Embassy of Canada in Moscow
The Embassy of Canada to Russia in Moscow is the diplomatic mission of Canada to Russia. Included in its mandate are the countries of Armenia and Uzbekistan. It
also provides visa services to residents of Belarus, Kazakhstan, Kyrgyzstan and Tajikistan.
</item 90>

<item 91>
Yuri Chesnokov (volleyball)
Yuri Borisovich Chesnokov (; January 22, 1933 – May 30, 2010) was a Russian volleyball player who competed for the Soviet Union in the 1964 Summer Olympics. He
was born in Moscow.
</item 91>

<item 92>
Moscow
Moscow is situated on the Moskva River in the Central Federal District of European Russia, making it Europe's most populated inland city. The city is well known
for its architecture, particularly its historic buildings such as Saint Basil's Cathedral with its brightly coloured domes. With over 40 percent of its
territory covered by greenery, it is one of the greenest capitals and major cities in Europe and the world, having the largest forest in an urban area within
its borders -- more than any other major city -- even before its expansion in 2012. The city has served as the capital of a progression of states, from the
medieval Grand Duchy of Moscow and the subsequent Tsardom of Russia to the Russian Empire to the Soviet Union and the contemporary Russian Federation.
</item 92>

<item 93>
Myanmar
In 1988, unrest over economic mismanagement and political oppression by the government led to widespread pro-democracy demonstrations throughout the country
known as the 8888 Uprising. Security forces killed thousands of demonstrators, and General Saw Maung staged a coup d'état and formed the State Law and Order
Restoration Council (SLORC). In 1989, SLORC declared martial law after widespread protests. The military government finalised plans for People's Assembly
elections on 31 May 1989. SLORC changed the country's official English name from the "Socialist Republic of the Union of Burma" to the "Union of Myanmar" in
1989.
</item 93>

<item 94>
Molotov–Ribbentrop Pact
On 22 August, one day after the talks broke down with France and Britain, Moscow revealed that Ribbentrop would visit Stalin the next day. This happened while
the Soviets were still negotiating with the British and French missions in Moscow. With the Western nations unwilling to accede to Soviet demands, Stalin
instead entered a secret Nazi–Soviet pact. On 24 August a 10-year non-aggression pact was signed with provisions that included: consultation, arbitration if
either party disagreed, neutrality if either went to war against a third power, no membership of a group "which is directly or indirectly aimed at the other".
</item 94>

<item 95>
1980 Summer Olympics boycott
The 1980 Summer Olympics boycott was one part of a number of actions initiated by the United States to protest the Soviet invasion of Afghanistan. The Soviet
Union, which hosted the 1980 Summer Olympics, and other countries would later boycott the 1984 Summer Olympics in Los Angeles.
</item 95>

<item 96>
Moscow Kremlin
The Moscow Kremlin (Russian: Моско́вский Кремль, tr. Moskovskiy Kreml, IPA: (mɐˈskofskjɪj krjemlj)), usually referred to as the Kremlin, is a fortified complex
at the heart of Moscow, overlooking the Moskva River to the south, Saint Basil's Cathedral and Red Square to the east, and the Alexander Garden to the west. It
is the best known of the kremlins (Russian citadels) and includes five palaces, four cathedrals, and the enclosing Kremlin Wall with Kremlin towers. Also within
this complex is the Grand Kremlin Palace that was formerly the tsar's Moscow residence. The complex serves as the official residence of the President of the
Russian Federation.
</item 96>

<item 97>
Warsaw Pact
On 25 February 1991, the Pact was declared at an end at a meeting of defense and foreign ministers from the remaining member states meeting in Hungary. On 1
July 1991, the Czechoslovak President Václav Havel formally declared an end to the Warsaw Treaty Organization of Friendship, Co-operation, and Mutual Assistance
which had been established in 1955. The USSR itself was dissolved in December 1991.
</item 97>

<item 98>
Sino-Tibetan relations during the Ming dynasty
During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that
the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin
Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma
Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement
made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions
from him.
</item 98>

<item 99>
Mahmoud Ahmadinejad
Mahmoud Ahmadinejad ( ), born Mahmoud Sabbaghian (, 28 October 1956), is an Iranian politician who served as the sixth President of Iran from 2005 to 2013. He
was also the main political leader of the Alliance of Builders of Islamic Iran, a coalition of conservative political groups in the country.
</item 99>

<item 100>
Australia Day 2012 protests
The Australia Day Protests of 2012 began with a commemoration at the Aboriginal Tent Embassy in Canberra to mark its 40th Anniversary and culminated in a
security scare which saw the Prime Minister and Opposition Leader of Australia escorted from a nearby Canberra venue amidst rowdy protesters. The protesters had
been advised of the leaders' whereabouts and misinformed of a statement by the opposition leader in relation to the Tent Embassy by a union official who had
received information about Abbott's statement and whereabouts from the prime minister's office.
</item 100>
=== END ITEM id=19799666f909204f ===
