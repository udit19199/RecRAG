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

=== ITEM id=55a433e7805d777b ===
Gold sentences and facts:
Sentence 0: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
  Fact 0.0: Sno*Drift is a rally racing event held annually in Montmorency County, Michigan.
  Fact 0.1: Sno*Drift has headquarters in Atlanta, Michigan.
  Fact 0.2: Sno*Drift is currently the first Rally America National Rally Championship event of the season.
  Fact 0.3: Sno*Drift is currently organized into three distinct rallies.
  Fact 0.4: One of the three Sno*Drift rallies is the national championship event covering both days of rallying.
  Fact 0.5: Two of the three Sno*Drift rallies are regional rally events, each covering one of the two days.
  Fact 0.6: Competitors may be entered in any or all of the Sno*Drift events simultaneously.
Sentence 1: In November 2014, development was underway, and Armie Hammer joined the cast. By April 2015, Aja Naomi King and Gabrielle Union joined the cast. In subsequent months, Penelope Ann Miller, Jackie Earle Haley, and Mark Boone Junior also joined. Filming took place in Georgia in May 2015 and lasted 27 days. Parker used the a cappella choir from Wiley College on the soundtrack. Parker had previously been part of a cast that portrayed historical figures from Wiley, in The Great Debaters.
  Fact 1.0: In November 2014, development of the film was underway, and Armie Hammer joined the cast.
  Fact 1.1: By April 2015, Aja Naomi King and Gabrielle Union joined the cast.
  Fact 1.2: In subsequent months, Penelope Ann Miller, Jackie Earle Haley, and Mark Boone Junior also joined the cast.
  Fact 1.3: Filming took place in Georgia in May 2015 and lasted 27 days.
  Fact 1.4: Parker used the a cappella choir from Wiley College on the soundtrack.
  Fact 1.5: Parker had previously been part of a cast that portrayed historical figures from Wiley, in The Great Debaters.
Sentence 2: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 2.0: The largest municipality by population in Georgia is Atlanta, with 420,003 residents.
  Fact 2.1: The smallest municipality by population in Georgia is Edge Hill, with 24 residents.
  Fact 2.2: The largest municipality by land area in Georgia is Augusta, a consolidated city-county.
  Fact 2.3: Augusta spans 302.47 sq mi (783.4 km).
  Fact 2.4: Edge Hill and Santa Claus are tied for the smallest municipality by land area in Georgia.
  Fact 2.5: Edge Hill and Santa Claus each cover 0.18 sq mi (0.47 km).
Sentence 3: Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
  Fact 3.0: Alpena Power Company is a public utility company.
  Fact 3.1: Alpena Power Company provides electricity to most of Alpena County, Michigan.
  Fact 3.2: Alpena Power Company also provides electricity to southeastern Presque Isle County.
  Fact 3.3: Alpena Power Company also provides electricity to the village of Hillman, in Montmorency County.
  Fact 3.4: The headquarters of Alpena Power Company are located in Alpena, Michigan.
  Fact 3.5: Alpena Power Company was founded in 1881 by George N. Fletcher.

Retrieved items:
<item 1>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 1>

<item 2>
The Birth of a Nation (2016 film)
In November 2014, development was underway, and Armie Hammer joined the cast. By April 2015, Aja Naomi King and Gabrielle Union joined the cast. In subsequent
months, Penelope Ann Miller, Jackie Earle Haley, and Mark Boone Junior also joined. Filming took place in Georgia in May 2015 and lasted 27 days. Parker used
the a cappella choir from Wiley College on the soundtrack. Parker had previously been part of a cast that portrayed historical figures from Wiley, in The Great
Debaters.
</item 2>

<item 3>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 3>

<item 4>
Tennessee
The state of Tennessee is rooted in the Watauga Association, a 1772 frontier pact generally regarded as the first constitutional government west of the
Appalachians. What is now Tennessee was initially part of North Carolina, and later part of the Southwest Territory. Tennessee was admitted to the Union as the
16th state on June 1, 1796. Tennessee was the last state to leave the Union and join the Confederacy at the outbreak of the U.S. Civil War in 1861. Occupied by
Union forces from 1862, it was the first state to be readmitted to the Union at the end of the war.
</item 4>

<item 5>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 5>

<item 6>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 6>

<item 7>
The Choice (2016 film)
Principal photography on the film began on October 13, 2014, in Wilmington, North Carolina, and lasted through November 21. For the first three days, the crew
and extras filmed at the Dockside Restaurant & Bar and Bridge Tender Marina along with actors, near Wrightsville Beach. On October 20, filming was taking place
at Hanover Seaside Club in Wrightsville Beach. The production later moved to downtown Wilmington, where filming took place in a house.
</item 7>

<item 8>
Tennessee
Tennessee was admitted to the Union on June 1, 1796 as the 16th state. It was the first state created from territory under the jurisdiction of the United States
federal government. Apart from the former Thirteen Colonies only Vermont and Kentucky predate Tennessee's statehood, and neither was ever a federal territory.
The state boundaries, according to the Constitution of the State of Tennessee, Article I, Section 31, stated that the beginning point for identifying the
boundary was the extreme height of the Stone Mountain, at the place where the line of Virginia intersects it, and basically ran the extreme heights of mountain
chains through the Appalachian Mountains separating North Carolina from Tennessee past the Indian towns of Cowee and Old Chota, thence along the main ridge of
the said mountain (Unicoi Mountain) to the southern boundary of the state; all the territory, lands and waters lying west of said line are included in the
boundaries and limits of the newly formed state of Tennessee. Part of the provision also stated that the limits and jurisdiction of the state would include
future land acquisition, referencing possible land trade with other states, or the acquisition of territory from west of the Mississippi River.
</item 8>

<item 9>
The Patriot (2000 film)
The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of
Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in
Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina,
along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as
authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume
designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
</item 9>

<item 10>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 10>
=== END ITEM id=55a433e7805d777b ===

=== ITEM id=a073ad7c4fe5f04a ===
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
Moscow Kremlin
The Moscow Kremlin (Russian: Моско́вский Кремль, tr. Moskovskiy Kreml, IPA: (mɐˈskofskjɪj krjemlj)), usually referred to as the Kremlin, is a fortified complex
at the heart of Moscow, overlooking the Moskva River to the south, Saint Basil's Cathedral and Red Square to the east, and the Alexander Garden to the west. It
is the best known of the kremlins (Russian citadels) and includes five palaces, four cathedrals, and the enclosing Kremlin Wall with Kremlin towers. Also within
this complex is the Grand Kremlin Palace that was formerly the tsar's Moscow residence. The complex serves as the official residence of the President of the
Russian Federation.
</item 1>

<item 2>
List of leaders of the Soviet Union
Under the 1977 Constitution of the Union of Soviet Socialist Republics (USSR), the Chairman of the Council of Ministers was the head of government and the
Chairman of the Presidium of the Supreme Soviet was the head of state. The office of the Chairman of the Council of Ministers was comparable to a prime minister
in the First World, whereas the office of the Chairman of the Presidium was comparable to a president in the First World. In the Soviet Union's seventy - year
history there was no official leader of the Soviet Union office, but during most of that era there was a de facto top leader who usually led the country through
the office of the Premier or the office of the General Secretary of the Communist Party of the Soviet Union (CPSU). In the ideology of Vladimir Lenin the head
of the Soviet state was a collegiate body of the vanguard party (see What Is to Be Done?).
</item 2>

<item 3>
Iran
On November 4, 1979, a group of students seized the United States Embassy and took the embassy with 52 personnel and citizens hostage, after the United States
refused to return Mohammad Reza Pahlavi to Iran to face trial in the court of the new regime. Attempts by the Jimmy Carter administration to negotiate for the
release of the hostages, and a failed rescue attempt, helped force Carter out of office and brought Ronald Reagan to power. On Jimmy Carter's final day in
office, the last hostages were finally set free as a result of the Algiers Accords.
</item 3>

<item 4>
Yosyf Zisels
He was a member of the Ukrainian Helsinki group (UHG), involved in the samizdat movement, human rights activist, prominent activist in the Jewish movement in
Ukraine, and a political prisoner.
</item 4>

<item 5>
Leonid Brezhnev
In domestic affairs, he presided over a steady decline in morale, marked by corruption, inefficiency, and rapidly widening weakness in technological advances,
especially computers. Nevertheless he was a force for political stability inside the Kremlin, maintaining his power despite his rapidly declining health after
1975.
</item 5>

<item 6>
Josip Broz Tito
In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April
1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to
respond to a similar invasion of Yugoslavia.
</item 6>

<item 7>
Josip Broz Tito
Tito's visits to the United States avoided most of the Northeast due to large minorities of Yugoslav emigrants bitter about communism in Yugoslavia. Security
for the state visits was usually high to keep him away from protesters, who would frequently burn the Yugoslav flag. During a visit to the United Nations in the
late 1970s emigrants shouted "Tito murderer" outside his New York hotel, for which he protested to United States authorities.
</item 7>

<item 8>
Vitaliy Kononov
Vitaly Mykolayovych Kononov (; born 2 April 1950 in Kobuleti, Adjara) was a candidate in the 2004 Ukrainian presidential election, nominated by the Green Party
of Ukraine, which he then chaired. He was a national deputy of Ukraine, and been concerned with issues such as youth politics, physical training and sport.
Since 1999, he has been a member of the Board of Ukrainian-wide union of democratic forces "Consent". He was also a presidential candidate in 1999, receiving
0.29% of the votes and finished 11th of 13 candidates.
</item 8>

<item 9>
Yasyn Khamid
Yasyn Khamid (; born 10 January 1993 in Kharkiv, Ukraine) is a professional Ukrainian football striker of Egyptian descent who last played for Zira FK in the
Azerbaijan Premier League.
</item 9>

<item 10>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 10>

<item 11>
Ar-Namys
Ar-Namys (, meaning "Dignity") is a political party in Kyrgyzstan founded on July 9, 1999 by former Prime Minister Felix Kulov. The party quickly became the
nation's leading opposition party but was barred from the 2000 parliamentary elections. However, since the party was barred its members formed a bloc with the
Democratic Movement of Kyrgyzstan. With Kulov serving time for criminal charges, the party's members worked over the next years to both clear his name and
establish a broad opposition coalition.
</item 11>

<item 12>
Soviet Union–United States relations
The relations between the United States of America and the Union of Soviet Socialist Republics (1922 -- 1991) succeeded the previous relations from 1776 to 1917
and predate today's relations that began in 1992. Full diplomatic relations between the two countries were established late due to mutual hostility. During
World War II, the two countries were briefly allies. At the end of the war, the first signs of post-war mistrust and hostility began to appear between the two
countries, escalating into the Cold War; a period of tense hostile relations, with periods of détente.
</item 12>

<item 13>
Yakov Chubin
Yakov Chubin also known as Yakov Shub (Mstsislaw, Mogilyov Governorate, 1893 – Moscow, November 1956) served as the seventh General Secretary of the Communist
Party of the Turkmen SSR.
</item 13>

<item 14>
2008 Summer Olympics torch relay
Xinhua and CCTV quoted relay spectators who condemned the protests, to a greater extent than most Western media, but did not quote any alternate viewpoints,
providing no coverage of support for the protests by some ordinary citizens in Western countries. It quoted athletes who expressed pride at taking part in the
relays, to a greater extent than Western media, but not those who, like Marie-José Pérec, expressed understanding and support for the protestors. The Beijing
Organising Committee for the Games mentioned the "smiling faces of the elderly, children and the artists on the streets", of cheering and supportive Londoners.
Xinhua said that protesters were "radicals" who "trampled human rights" and whose activities were condemned by "the people of the world who cordially love the
Olympic spirit".
</item 14>

<item 15>
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 15>

<item 16>
1980 Summer Olympics boycott
The 1980 Summer Olympics boycott was one part of a number of actions initiated by the United States to protest the Soviet invasion of Afghanistan. The Soviet
Union, which hosted the 1980 Summer Olympics, and other countries would later boycott the 1984 Summer Olympics in Los Angeles.
</item 16>

<item 17>
Guinea-Bissau
On the evening of 12 April 2012, members of the country's military staged a coup d'état and arrested the interim president and a leading presidential candidate.
Former vice chief of staff, General Mamadu Ture Kuruma, assumed control of the country in the transitional period and started negotiations with opposition
parties.
</item 17>

<item 18>
Palace of the Soviets
The Palace of the Soviets (, "Dvorets Sovetov") was a project to construct an administrative center and a congress hall in Moscow, Russian SFSR, Soviet Union
(present-day Russian Federation) near the Kremlin, on the site of the demolished Cathedral of Christ the Saviour. The architectural contest for the Palace of
the Soviets (1931–1933) was won by Boris Iofan's neoclassical concept, subsequently revised by Iofan, Vladimir Shchuko and Vladimir Gelfreikh into a skyscraper.
If built, it would have become the world's tallest structure of its time. Construction started in 1937, and was terminated by the German invasion in 1941. In
1941–1942, its steel frame was disassembled for use in fortifications and bridges. Construction was never resumed. In 1958, the foundations of the Palace were
converted into what would become the world's largest open-air swimming pool, the Moskva Pool. The Cathedral was rebuilt in 1995–2000.
</item 18>

<item 19>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 19>

<item 20>
Federalism
The post-Imperial nature of Russian subdivision of government changed towards a generally autonomous model which began with the establishment of the USSR (of
which Russia was governed as part). It was liberalized in the aftermath of the Soviet Union, with the reforms under Boris Yeltsin preserving much of the Soviet
structure while applying increasingly liberal reforms to the governance of the constituent republics and subjects (while also coming into conflict with Chechen
secessionist rebels during the Chechen War). Some of the reforms under Yeltsin were scaled back by Vladimir Putin.
</item 20>

<item 21>
Dissolution of the Soviet Union
On September 30, 1989, thousands of Belorussians, denouncing local leaders, marched through Minsk to demand additional cleanup of the 1986 Chernobyl disaster
site in Ukraine. Up to 15,000 protesters wearing armbands bearing radioactivity symbols and carrying the banned red-and-white Belorussian national flag filed
through torrential rain in defiance of a ban by local authorities. Later, they gathered in the city center near the government's headquarters, where speakers
demanded resignation of Yefrem Sokolov, the republic's Communist Party leader, and called for the evacuation of half a million people from the contaminated
zones.
</item 21>

<item 22>
2008 Summer Olympics torch relay
Thailand: The April 18 relay through Bangkok was the Olympic flame's first visit to Thailand. The relay covered just over 10 km, and included Bangkok's
Chinatown. The torch was carried past Democracy Monument, Chitralada Palace and a number of other city landmarks. M.R. Narisa Chakrabongse, Green World
Foundation (GWF) chairwoman, withdrew from the torch-running ceremony, protesting against China's actions in Tibet. Several hundred protesters were present,
along with Olympic supporters. Thai authorities threatened to arrest foreign protesters and ban them from future entry into Thailand. A coalition of Thai human
rights groups announced that it would organise a "small demonstration" during the relay, and several hundred people did indeed take part in protests, facing
Beijing supporters. Intended torchbearer Mom Rajawongse Narissara Chakrabongse boycotted the relay, to protest against China's actions in Tibet. In Bangkok,
students told the media that the Chinese Embassy provided them with transportation and gave them shirts to wear.
</item 22>

<item 23>
Dissolution of the Soviet Union
In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's
Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of
stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people
participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras
Shevchenko.
</item 23>

<item 24>
Dissolution of the Soviet Union
This liberalization, however, fostered nationalist movements and ethnic disputes within the Soviet Union. It also led indirectly to the revolutions of 1989, in
which Soviet-imposed communist regimes of the Warsaw Pact were peacefully toppled (Romania excepted), which in turn increased pressure on Gorbachev to introduce
greater democracy and autonomy for the Soviet Union's constituent republics. Under Gorbachev's leadership, the Communist Party of the Soviet Union in 1989
introduced limited competitive elections to a new central legislature, the Congress of People's Deputies (although the ban on other political parties was not
lifted until 1990).
</item 24>

<item 25>
Tolyatti
The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing
location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving
secretary of the Italian Communist Party).
</item 25>

<item 26>
Yasyn Khamid
Khamid is product of youth team systems of UFK Kharkiv. He spent 6 years played for FC Metalurh Donetsk Reserves and Youth Team and went on loan in the
Ukrainian First League club FC Stal Alchevsk. He made his debut for FC Stal entering as a second-half substitute against FC Zirka Kirovohrad on 26 July 2014 in
Ukrainian First League.
</item 26>

<item 27>
Russia
Judiciary: The Constitutional Court, Supreme Court and lower federal courts, whose judges are appointed by the Federation Council on the recommendation of the
President, interpret laws and can overturn laws they deem unconstitutional.The president is elected by popular vote for a six-year term (eligible for a second
term, but not for a third consecutive term). Ministries of the government are composed of the Premier and his deputies, ministers, and selected other
individuals; all are appointed by the President on the recommendation of the Prime Minister (whereas the appointment of the latter requires the consent of the
State Duma). Leading political parties in Russia include United Russia, the Communist Party, the Liberal Democratic Party, and A Just Russia. In 2017, Russia
was ranked as 135th of 167 countries in the Democracy Index, compiled by The Economist Intelligence Unit, while the World Justice Project, as of 2014, ranked
Russia 80th of 99 countries surveyed in terms of rule of law.
</item 27>

<item 28>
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
</item 28>

<item 29>
Kremlin Senate
The Kremlin Senate () is a building within the grounds of the Moscow Kremlin in Russia. Initially constructed from 1776 to 1787, it originally housed the Moscow
branch of the Governing Senate, the highest judiciary and legislative office of Imperial Russia. Currently, it houses the Russian presidential administration
and is a highly secured and restricted area closed to the public. At present, only the southern corner façade, opposite the Tsar Cannon can be viewed.
</item 29>

<item 30>
Modern history
The Russian Civil War was a multi-party war that occurred within the former Russian Empire after the Russian provisional government collapsed and the Soviets
under the domination of the Bolshevik party assumed power, first in Petrograd (St. Petersburg) and then in other places. In the wake of the October Revolution,
the old Russian Imperial Army had been demobilized; the volunteer-based Red Guard was the Bolsheviks' main military force, augmented by an armed military
component of the Cheka, the Bolshevik state security apparatus. There was an instituted mandatory conscription of the rural peasantry into the Red Army.
Opposition of rural Russians to Red Army conscription units was overcome by taking hostages and shooting them when necessary in order to force compliance.
Former Tsarist officers were utilized as "military specialists" (voenspetsy), taking their families hostage in order to ensure loyalty. At the start of the war,
three-fourths of the Red Army officer corps was composed of former Tsarist officers. By its end, 83% of all Red Army divisional and corps commanders were
ex-Tsarist soldiers.
</item 30>

<item 31>
Russian Soviet Federative Socialist Republic
The Russian SFSR was controlled by the Communist Party of the Soviet Union, until the abortive 1991 August coup, which prompted President Yeltsin to suspend the
recently created Communist Party of the Russian Soviet Federative Socialist Republic.
</item 31>

<item 32>
Uzbekistan
Following 11 September 2001 terrorist attacks in the U.S., Uzbekistan approved the U.S. Central Command's request for access to an air base, the Karshi-Khanabad
airfield, in southern Uzbekistan. However, Uzbekistan demanded that the U.S. withdraw from the airbases after the Andijan massacre and the U.S. reaction to this
massacre. The last US troops left Uzbekistan in November 2005.
</item 32>

<item 33>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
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
Dissolution of the Soviet Union
On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time, and the Russian
tricolor was raised in its place, symbolically marking the end of the Soviet Union. The next day, December 26, 1991, the Council of Republics, the upper chamber
of the Union's Supreme Soviet, issued a formal Declaration recognizing that the Soviet Union had ceased to exist as a state and subject of international law,
and voted both itself and the Soviet Union out of existence (the other chamber of the Supreme Soviet, the Council of the Union, had been unable to work since
December 12, 1991, when the recall of the Russian deputies left it without a quorum). The following day Yeltsin moved into Gorbachev's former office, though the
Russian authorities had taken over the suite two days earlier. By December 31, 1991, the few remaining Soviet institutions that had not been taken over by
Russia ceased operation, and individual republics assumed the central government's role.
</item 35>

<item 36>
Azerbaijan People's Government
The Firqah-i Dimukrat, or Azerbaijani Democratic Party (ADP), publicly announced its formation in Tabriz on September 3, 1945 by a group of veteran communists
headed by Ja'far Pishevari. After the announcement, the communist, Soviet-supported Tudeh party dissolved its Azerbaijan chapter and ordered its members to join
ADP. ADP expanded throughout Iranian Azerbaijan, and initiated a local coup d'état with help from Soviet army, who prevented the Iranian army from intervening.
During the first week of September 1945, the Azerbaijani Democratic Party, led by Ja'far Pishevari, a long-time leader of the revolutionary movement in Gilan,
declared itself to be in control of Iranian Azerbaijan, promised liberal democratic reforms, and disbanded the local branch of Tudeh. Later in September 1945,
at its first congress, the Azerbaijani Democratic Party authorized the formation of a peasant's militia.
</item 36>

<item 37>
Kazakhstan at the Olympics
Kazakhstan first participated at the Olympic Games as an independent nation in 1994, and has sent athletes to compete in every Games since then. Prior to the
dissolution of the Soviet Union, Kazakh athletes competed as part of the Soviet Union at the Olympics, and were also part of the Unified Team in 1992.
</item 37>

<item 38>
Imperialism
Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued
that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued
that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in
action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai,
considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
</item 38>

<item 39>
Azerbaijan People's Government
This militia started a bloodless coup on November 18, 1945 and by November 21, 1945 they had captured all remaining government posts in the province, and
Iranian Azerbaijan "became an autonomous republic under the direction of a 39-member national executive committee".  The reality of the power seems to have been
exercised by Mohammed Biriya, the Minister of Propaganda and head of the local secret police.At the same time, the US was steadily increasing its military
assistance to the Iranian government. Under pressure by the Western powers, the Soviet Union revoked its support of the newly created state and the Iranian
military succeeded in re-establishing Iranian rule in November 1946. According to Tadeusz Swietochowski:
</item 39>

<item 40>
Australia Day 2012 protests
The Australia Day Protests of 2012 began with a commemoration at the Aboriginal Tent Embassy in Canberra to mark its 40th Anniversary and culminated in a
security scare which saw the Prime Minister and Opposition Leader of Australia escorted from a nearby Canberra venue amidst rowdy protesters. The protesters had
been advised of the leaders' whereabouts and misinformed of a statement by the opposition leader in relation to the Tent Embassy by a union official who had
received information about Abbott's statement and whereabouts from the prime minister's office.
</item 40>

<item 41>
Armenia
The TSFSR existed from 1922 to 1936, when it was divided up into three separate entities (Armenian SSR, Azerbaijan SSR, and Georgian SSR). Armenians enjoyed a
period of relative stability under Soviet rule. They received medicine, food, and other provisions from Moscow, and communist rule proved to be a soothing balm
in contrast to the turbulent final years of the Ottoman Empire. The situation was difficult for the church, which struggled under Soviet rule. After the death
of Vladimir Lenin, Joseph Stalin took the reins of power and began an era of renewed fear and terror for Armenians.
</item 41>

<item 42>
Oleg Petrovich Orlov
Oleg Petrovich Orlov (born April 4, 1953 in Moscow) is a biologist, participator in post-soviet human rights movements in Russia, chairman of the Board of Human
Rights Center “Memorial,” executive board member of the Center's International, Historic-Educational Society. From 2004-2006 was in the President of the Russian
Federation's council for the development of civil society and human rights institutions. Laureate of the “For Freedom of Thought” award, given in honor of
Andrei Sakharov (2009). Member of the federal political council movement “Solidarity.”
</item 42>

<item 43>
Tiananmen Incident
The Tiananmen Incident took place on 5 April 1976, at Tiananmen Square in Beijing, China. The incident occurred on the traditional day of mourning, the Qingming
Festival, after the Nanjing Incident, and was triggered by the death of Premier Zhou Enlai earlier that year. Some people strongly disapproved of the removal of
the displays of mourning, and began gathering in the Square to protest against the central authorities, then largely under the auspices of the Gang of Four, who
ordered the Square to be cleared.
</item 43>

<item 44>
Zhdanov Doctrine
The Zhdanov Doctrine (also called Zhdanovism or Zhdanovshchina; ) was a Soviet cultural doctrine developed by Central Committee secretary Andrei Zhdanov in
1946. It proposed that the world was divided into two camps: the "imperialistic", headed by the United States; and "democratic", headed by the Soviet Union. The
main principle of the Zhdanov doctrine was often summarized by the phrase "The only conflict that is possible in Soviet culture is the conflict between good and
best". Zhdanovism soon became a Soviet cultural policy, meaning that Soviet artists, writers and intelligentsia in general had to conform to the party line in
their creative works. Under this policy, artists who failed to comply with the government's wishes risked persecution. The policy remained in effect until the
death of Joseph Stalin in 1953.
</item 44>

<item 45>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 45>

<item 46>
KVN
For more than 20 years TV broadcasts of KVN games receive the highest ratings in Russia. The popularity of the game is so high that even politicians use it as
an opportunity to gain extra points, Boris Yeltsin, Vladimir Putin and Dmitry Medvedev attended games played before the elections. The game of KVN helps in
interstate relationships. The CIS–Israel game broadcast on September 19, 1992 helped in warming up relationships between the two countries (mostly on Russia's
side). KVN became part of the culture, illustrated by the fact that it became a game of choice in Russian-speaking communities around the globe.
</item 46>

<item 47>
Leonid Brezhnev
Leonid Ilyich Brezhnev (; Russian: Леони́д Ильи́ч Бре́жнев, IPA: [lʲɪɐˈnʲid ɪˈlʲjidʑ ˈbrʲeʐnʲɪf] (listen); Ukrainian: Леоні́д Іллі́ч Бре́жнєв, 19 December 1906
(O.S. 6 December) – 10 November 1982) was a Soviet politician. The fifth leader of the Soviet Union, he was General Secretary of the Central Committee of the
governing Communist Party of the Soviet Union (CPSU) from 1964 until his death in 1982. Ideologically, he was a Marxist-Leninist. He presided over the Soviet
Union's greatest involvement in world affairs, including détente with the West. But he also increasingly confronted the Sino-Soviet split, which divided and
weakened communist parties across the world.
</item 47>

<item 48>
History of Central Asia
With the collapse of the Soviet Union in 1991, five Central Asian countries gained independence -- Kazakhstan, Uzbekistan, Turkmenistan, Kyrgyzstan, and
Tajikistan. In all of the new states, former Communist Party officials retained power as local strongmen.
</item 48>

<item 49>
Occupation of Gori
The Occupation of Gori was the military occupation of Gori and its surrounding areas by Russian military forces, which started on 13 August 2008 as part of the
Russo-Georgian War, and ended with the withdrawal of Russian units from the city on 22 August 2008.
</item 49>

<item 50>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 50>
=== END ITEM id=a073ad7c4fe5f04a ===
