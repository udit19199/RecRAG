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

This file has 8 items.

=== ITEM id=0f7655f6fa6dd5f3 ===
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
Dunn Spur
Dunn Spur () is a prominent rock spur which descends from Mount Blackburn and extends for along the north side of Van Reeth Glacier, in the Queen Maud Mountains
of Antarctica. It was mapped by the United States Geological Survey from surveys and from U.S. Navy air photos, 1960–63, and was named by the Advisory Committee
on Antarctic Names for Thomas H. Dunn of U.S. Navy Squadron VX-6, an aircrewman on photographic aircraft over Antarctica on Operation Deep Freeze 1964, 1966 and
1967.
</item 1>

<item 2>
G. Homer Durham
George Homer Durham (February 4, 1911 – January 10, 1985) was an American academic administrator and was a general authority of The Church of Jesus Christ of
Latter-day Saints (LDS Church) from 1977 until his death.
</item 2>

<item 3>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 3>

<item 4>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 4>

<item 5>
History of health care reform in the United States
After the Civil War, the federal government established the first system of medical care in the South, known as the Freedmen's Bureau. The government
constructed 40 hospitals, employed over 120 physicians, and treated well over one million sick and dying former slaves. The hospitals were short lived, lasting
from 1865 to 1870. Freedmen's Hospital in Washington, DC remained in operation until the late nineteenth century, when it became part of Howard University.
</item 5>

<item 6>
Fire (Arthur Brown song)
``Fire ''is a 1968 song written by Arthur Brown, Vincent Crane, Mike Finesilver and Peter Ker. Performed by The Crazy World of Arthur Brown, it was released as
a single and on the band's debut album, also called The Crazy World of Arthur Brown. The single reached no. 1 in the United Kingdom (in August 1968) and in
Canada. In October, it reached No. 2 in the United States Billboard charts and No. 19 in Australia. It also reached No. 3 in Germany, No. 4 in France, No. 6 in
the Netherlands, No. 7 in Austria, No. 8 in Ireland, and No. 18 in Finland.`` Fire'' sold over one million copies, and was awarded a gold disc.
</item 6>

<item 7>
Hawk Nelson
Dunn's departure from the band, with Steingard replacing him on vocals marked the shift in the band's genre from fast-paced pop punk to a softer, contemporary
alternative pop rock. On December 11, 2012, Hawk Nelson announced they had signed with Fair Trade Services. "Made" was released on April 2, 2013. The album's
release was preceded by the release of the album's debut single on January 15, 2013, "Words", featuring Bart Millard of MercyMe, which reached No. 1 on the
Christian Hot AC/CHR charts.
</item 7>

<item 8>
Col. Crawford Burn Site Monument
The Colonel Crawford Burn Site Monument is a war monument in rural Wyandot County, Ohio, United States. Placed in the 1870s, it commemorates the death by
burning of Colonel William Crawford during the concluding years of the American Revolution. The stone monument itself was long the subject of local interest,
and it has been named a historic site.
</item 8>

<item 9>
Gerold C. Dunn
Gerold Camarillo Dunn (July 11, 1911 – July 19, 1980) was an American attorney and jurist, who served as an Associate Justice of the California Court of Appeal
for the Second Appellate District in Division 4 from 1968 to 1977 and a Judge of the Los Angeles County Superior Court from 1967 to 1968. Dunn was appointed to
both posts by California Governor Ronald Reagan.
</item 9>

<item 10>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 10>

<item 11>
The Needle and the Damage Done
``The Needle and the Damage Done ''is a song by Neil Young that describes the destruction caused by the heroin addiction of musicians he knew. Though not
specifically about him, the song was inspired by the heroin addiction of his friend and Crazy Horse bandmate Danny Whitten. It previews the theme of the
Tonight's the Night album that reflects Young's grief over the heroin overdose and death of both Whitten and Bruce Berry, a roadie for Young and Crazy Horse.
</item 11>

<item 12>
Parker F. Dunn
Parker F. Dunn (August 8, 1890 – October 23, 1918) was an American soldier serving in the United States Army during World War I who received the Medal of Honor
for bravery.
</item 12>

<item 13>
Battle of Bunker Hill
400 3,000 + Casualties and losses 115 killed, 305 wounded, 30 captured (20 POWs died) Total: 450 19 officers killed 62 officers wounded 207 soldiers killed 766
soldiers wounded Total: 1,054
</item 13>

<item 14>
Lamb of God (band)
In 1994, guitarists Mark Morton and Matt Conner, bassist John Campbell and drummer Chris Adler started a band named Burn the Priest. The band members knew each
other from the college they were all attending, Virginia Commonwealth University, in Richmond, Virginia. Morton and Conner left the band soon after its
inception to pursue a master's degree and work on other bands respectively. Adler and Campbell replaced Morton with Abe Spear. For the next five years, the band
practiced in Richmond and around Virginia. In 1995, the band released its self-titled first demo. After the demo, Burn the Priest recorded two split EPs with
Agents of Satan and ZED respectively. After the band's first three demos, Burn the Priest added vocalist Randall Blythe to its line up.
</item 14>

<item 15>
Spontaneous human combustion
In December 2010, the death of Michael Faherty in County Galway, Ireland, was recorded as ``spontaneous combustion ''by the coroner. The doctor, Ciaran
McLoughlin, made this statement at the inquiry into the death:`` This fire was thoroughly investigated and I'm left with the conclusion that this fits into the
category of spontaneous human combustion, for which there is no adequate explanation.''
</item 15>

<item 16>
The Bronx
Starting in the 1970s, the Bronx often symbolized violence, decay, and urban ruin. The wave of arson in the South Bronx in the 1960s and 1970s inspired the
observation that "The Bronx is burning": in 1974 it was the title of both a New York Times editorial and a BBC documentary film. The line entered the
pop-consciousness with Game Two of the 1977 World Series, when a fire broke out near Yankee Stadium as the team was playing the Los Angeles Dodgers. Numerous
fires had previously broken out in the Bronx prior to this fire. As the fire was captured on live television, announcer Howard Cosell is wrongly remembered to
have said something like, "There it is, ladies and gentlemen: the Bronx is burning". Historians of New York City frequently point to Cosell's remark as an
acknowledgement of both the city and the borough's decline. A new feature-length documentary film by Edwin Pagan called Bronx Burning is in production in 2006,
chronicling what led up to the numerous arson-for-insurance fraud fires of the 1970s in the borough.
</item 16>

<item 17>
Dunbar Hospital
The Dunbar Hospital was the first hospital for the black community in Detroit, Michigan. It is located at 580 Frederick Street, and is currently the
administrative headquarters of the Detroit Medical Society. It was listed on the National Register of Historic Places in 1979.
</item 17>

<item 18>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 18>

<item 19>
Battle of Bunker Hill
Battle of Bunker Hill Part of the American Revolutionary War Death of General Warren at the Battle of Bunker Hill by John Trumbull Date June 17, 1775 Location
Charlestown, Massachusetts 42 ° 22 ′ 34.9 ''N 71 ° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Coordinates: 42 ° 22 ′ 34.9 ''N 71
° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Result Pyrrhic British victory Territorial changes British capture Charlestown
Peninsula Belligerents United Colonies Connecticut Massachusetts New Hampshire Rhode Island Great Britain Commanders and leaders William Prescott Israel Putnam
Joseph Warren † John Stark William Howe Thomas Gage Sir Robert Pigot James Abercrombie † Henry Clinton Samuel Graves John Pitcairn † Strength ~ 2,400 3,000 +
Casualties and losses 115 killed,
</item 19>

<item 20>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 20>
=== END ITEM id=0f7655f6fa6dd5f3 ===

=== ITEM id=1a1ca955259d1b10 ===
Gold sentences and facts:
Sentence 0: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 0.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions.
  Fact 0.1: The four former regions of modern-day Saudi Arabia were Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 0.2: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 0.3: Ibn Saud united the four regions into a single state.
  Fact 0.4: Ibn Saud united the four regions through a series of conquests beginning in 1902.
  Fact 0.5: Ibn Saud's conquests began in 1902 with the capture of Riyadh.
  Fact 0.6: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 0.7: Saudi Arabia has since been an absolute monarchy.
  Fact 0.8: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 0.9: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 0.10: The global spread of Wahhabism is largely financed by the oil and gas trade.
  Fact 0.11: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 0.12: 'The Land of the Two Holy Mosques' refers to Al-Masjid al-Haram in Mecca and Al-Masjid an-Nabawi in Medina.
  Fact 0.13: Mecca and Medina are the two holiest places in Islam.
  Fact 0.14: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 0.15: As of 2013, 20 million of Saudi Arabia's population were Saudi nationals.
  Fact 0.16: As of 2013, 8 million of Saudi Arabia's population were foreigners.
  Fact 0.17: As of 2017, Saudi Arabia's population is 33 million.
  Fact 0.18: The state's official language is Arabic.
Sentence 1: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 1.0: Israel is a sovereign country in the Middle East.
  Fact 1.1: Israel is on the southeastern shore of the Mediterranean Sea.
  Fact 1.2: Israel is on the northern shore of the Red Sea.
  Fact 1.3: Israel has land borders with Lebanon to the north.
  Fact 1.4: Israel has a land border with Syria to the northeast.
  Fact 1.5: Israel has a land border with Jordan on the east.
  Fact 1.6: Israel has land borders with the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 1.7: Israel has a land border with Egypt to the southwest.
  Fact 1.8: Israel contains geographically diverse features within its relatively small area.
  Fact 1.9: Israel's economy and technology center is Tel Aviv.
  Fact 1.10: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 1.11: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 1.12: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 1.13: In 2017, 74.7% of Israel's population was Jewish.
  Fact 1.14: In 2017, 20.8% of Israel's population was Arab.
  Fact 1.15: In 2017, 4.5% of Israel's population was of other backgrounds.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 2.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 2.4: Saudi Arabia's extensive coastlines provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 2.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 2.6: Most of Saudi Arabia's boundaries with the United Arab Emirates, Oman, and the Republic of Yemen are undefined.
  Fact 2.7: The exact size of Saudi Arabia remains unknown.
  Fact 2.8: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.9: The Saudi government estimate of the country's area is 2,217,949 square kilometres.
  Fact 2.10: Other reputable estimates of Saudi Arabia's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 2.11: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 2.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer, ending the eight-year conflict between the Persian Gulf neighbors.
  Fact 3.0: Bradley Peniston says the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer.
  Fact 3.1: The ceasefire ended the eight-year conflict between Iran and Iraq.
  Fact 3.2: Iran and Iraq are Persian Gulf neighbors.

Retrieved items:
<item 1>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 1>

<item 2>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 2>

<item 3>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 3>

<item 4>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 4>

<item 5>
Kazakhstan
It shares borders of 6,846 kilometres (4,254 mi) with Russia, 2,203 kilometres (1,369 mi) with Uzbekistan, 1,533 kilometres (953 mi) with China, 1,051
kilometres (653 mi) with Kyrgyzstan, and 379 kilometres (235 mi) with Turkmenistan. Major cities include Nur-Sultan, Almaty, Karagandy, Shymkent, Atyrau, and
Oskemen. It lies between latitudes 40° and 56° N, and longitudes 46° and 88° E. While located primarily in Asia, a small portion of Kazakhstan is also located
west of the Urals in Eastern Europe.Kazakhstan's terrain extends west to east from the Caspian Sea to the Altay Mountains and north to south from the plains of
Western Siberia to the oases and deserts of Central Asia. The Kazakh Steppe (plain), with an area of around 804,500 square kilometres (310,600 sq mi), occupies
one-third of the country and is the world's largest dry steppe region.
</item 5>

<item 6>
Armenia
During the late 6th century BC, the first geographical entity that was called Armenia by neighboring populations was established under the Orontid Dynasty
within the Achaemenid Empire, as part of the latters' territories. The kingdom became fully sovereign from the sphere of influence of the Seleucid Empire in 190
BC under King Artaxias I and begun the rule of the Artaxiad dynasty. Armenia reached its height between 95 and 66 BC under Tigranes the Great, becoming the most
powerful kingdom of its time east of the Roman Republic.
</item 6>

<item 7>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 7>

<item 8>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 8>

<item 9>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 9>

<item 10>
History of Central Asia
With the collapse of the Soviet Union in 1991, five Central Asian countries gained independence -- Kazakhstan, Uzbekistan, Turkmenistan, Kyrgyzstan, and
Tajikistan. In all of the new states, former Communist Party officials retained power as local strongmen.
</item 10>
=== END ITEM id=1a1ca955259d1b10 ===

=== ITEM id=4a3587320e06cff2 ===
Gold sentences and facts:
Sentence 0: Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice. A Japanese fishing village was located near the Long Wharf while small numbers of Chinese lived or worked in both Santa Monica and Venice. The two ethnic minorities were often viewed differently by White Americans who were often well-disposed towards the Japanese but condescending towards the Chinese. The Japanese village fishermen were an integral economic part of the Santa Monica Bay community.
  Fact 0.0: Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice.
  Fact 0.1: A Japanese fishing village was located near the Long Wharf.
  Fact 0.2: Small numbers of Chinese lived or worked in both Santa Monica and Venice.
  Fact 0.3: The Japanese and Chinese minorities were often viewed differently by White Americans.
  Fact 0.4: White Americans were often well-disposed towards the Japanese.
  Fact 0.5: White Americans were often condescending towards the Chinese.
  Fact 0.6: The Japanese village fishermen were an integral economic part of the Santa Monica Bay community.
Sentence 1: EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic spelling of "MRC", the initials for Mercury Record Company.
  Fact 1.0: EmArcy Records is a jazz record label founded in 1954 by Mercury Records.
  Fact 1.1: EmArcy Records is today a European jazz label owned by Universal Music Group.
  Fact 1.2: The name EmArcy is a phonetic spelling of 'MRC'.
  Fact 1.3: 'MRC' is the initials for Mercury Record Company.
Sentence 2: Study in Brown (EmArcy Records, 1955) is a Clifford Brown and Max Roach album. The album consists predominantly of originals by members of the band. The songs "Lands End", by tenor saxophonist Harold Land, and "Sandu", by Brown, have gone on to become jazz standards. The song "George's Dilemma" is also known as "Ulcer Department". Brown's solo on "Cherokee" is among the most acclaimed solos in jazz.
  Fact 2.0: Study in Brown is a 1955 album released by EmArcy Records.
  Fact 2.1: Study in Brown is a Clifford Brown and Max Roach album.
  Fact 2.2: The album consists predominantly of originals by members of the band.
  Fact 2.3: The song 'Lands End' is by tenor saxophonist Harold Land.
  Fact 2.4: The song 'Sandu' is by Brown.
  Fact 2.5: 'Lands End' and 'Sandu' have gone on to become jazz standards.
  Fact 2.6: The song 'George's Dilemma' is also known as 'Ulcer Department'.
  Fact 2.7: Brown's solo on 'Cherokee' is among the most acclaimed solos in jazz.
Sentence 3: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 3.0: The Right Stuff Records is a reissue record label.
  Fact 3.1: The Right Stuff Records was part of EMI.
  Fact 3.2: EMI is now owned by Universal Music Group.
  Fact 3.3: The Right Stuff Records is based out of Santa Monica, California.

Retrieved items:
<item 1>
Nanjing
As in most of eastern China the ethnic makeup of Nanjing is predominantly Han nationality (98.56 percent), with 50 other minority nationalities. In 1999, 77,394
residents belonged to minority nationalities, among which the vast majority (64,832) were Hui nationalities, contributing 83.76 percent to the minority
population. The second and third largest minority groups were Manchu (2,311) and Zhuang (533) nationalities. Most of the minority nationalities resided in
Jianye District, comprising 9.13 percent of the district's population.
</item 1>

<item 2>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 2>

<item 3>
Multiracial Americans
Some multiracial individuals feel marginalized by U.S. society. For example, when applying to schools or for a job, or when taking standardized tests, Americans
are sometimes asked to check boxes corresponding to race or ethnicity. Typically, about five race choices are given, with the instruction to "check only one."
While some surveys offer an "other" box, this choice groups together individuals of many different multiracial types (ex: European Americans/African-Americans
are grouped with Asian/Native American Indians).
</item 3>

<item 4>
Multiracial Americans
Racial discrimination continued to be enacted in new laws in the 20th century, for instance the one-drop rule was enacted in Virginia's 1924 Racial Integrity
Law and in other southern states, in part influenced by the popularity of eugenics and ideas of racial purity. People buried fading memories that many whites
had multiracial ancestry. Many families were multiracial. Similar laws had been proposed but not passed in the late nineteenth century in South Carolina and
Virginia, for instance. After regaining political power in Southern states by disenfranchising blacks, white Democrats passed laws to impose Jim Crow and racial
segregation to restore white supremacy. They maintained these until forced to change in the 1960s and after by enforcement of federal legislation authorizing
oversight of practices to protect the constitutional rights of African Americans and other minority citizens.
</item 4>

<item 5>
Study in Brown
Study in Brown (EmArcy Records, 1955) is a Clifford Brown and Max Roach album. The album consists predominantly of originals by members of the band. The songs
"Lands End", by tenor saxophonist Harold Land, and "Sandu", by Brown, have gone on to become jazz standards. The song "George's Dilemma" is also known as "Ulcer
Department". Brown's solo on "Cherokee" is among the most acclaimed solos in jazz.
</item 5>

<item 6>
Brown and Roach Incorporated
Brown and Roach Incorporated is an album by American jazz trumpeter Clifford Brown and drummer Max Roach featuring tracks recorded in August 1954 and released
on the EmArcy label.
</item 6>

<item 7>
Race (human categorization)
Abu el-Haj argues that genomics and the mapping of lineages and clusters liberates "the new racial science from the older one by disentangling ancestry from
culture and capacity."[citation needed] As an example, she refers to recent work by Hammer et al., which aimed to test the claim that present-day Jews are more
closely related to one another than to neighbouring non-Jewish populations. Hammer et al. found that the degree of genetic similarity among Jews shifted
depending on the locus investigated, and suggested that this was the result of natural selection acting on particular loci. They focused on the non-recombining
Y-chromosome to "circumvent some of the complications associated with selection".
</item 7>

<item 8>
Race (human categorization)
Coop et al. (2009) found "a selected allele that strongly differentiates the French from both the Yoruba and Han could be strongly clinal across Europe, or at
high frequency in Europe and absent elsewhere, or follow any other distribution according to the geographic nature of the selective pressure. However, we see
that the global geographic distributions of these putatively selected alleles are largely determined simply by their frequencies in Yoruba, French and Han
(Figure 3). The global distributions fall into three major geographic patterns that we interpret as non-African sweeps, west Eurasian sweeps and East Asian
sweeps, respectively."
</item 8>

<item 9>
Detroit
While Blacks/African-Americans comprised only 13 percent of Michigan's population in 2010, they made up nearly 82 percent of Detroit's population. The next
largest population groups were Whites, at 10 percent, and Hispanics, at 6 percent. According to the 2010 Census, segregation in Detroit has decreased in
absolute and in relative terms. In the first decade of the 21st century, about two-thirds of the total black population in metropolitan area resided within the
city limits of Detroit. The number of integrated neighborhoods has increased from 100 in 2000 to 204 in 2010. The city has also moved down the ranking, from
number one most segregated to number four. A 2011 op-ed in The New York Times attributed the decreased segregation rating to the overall exodus from the city,
cautioning that these areas may soon become more segregated. This pattern already happened in the 1970s, when apparent integration was actually a precursor to
white flight and resegregation. Over a 60-year period, white flight occurred in the city.
</item 9>

<item 10>
Race and ethnicity in the United States Census
President Franklin D. Roosevelt promoted a "good neighbor" policy that sought better relations with Mexico. In 1935 a federal judge ruled that three Mexican
immigrants were ineligible for citizenship because they were not white, as required by federal law. Mexico protested, and Roosevelt decided to circumvent the
decision and make sure the federal government treated Hispanics as white. The State Department, the Census Bureau, the Labor Department, and other government
agencies therefore made sure to uniformly classify people of Mexican descent as white. This policy encouraged the League of United Latin American Citizens in
its quest to minimize discrimination by asserting their whiteness.
</item 10>
=== END ITEM id=4a3587320e06cff2 ===

=== ITEM id=66fa0bc373ead48a ===
Gold sentences and facts:
Sentence 0: KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures, LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
  Fact 0.0: KKVU (104.5 FM, 'U 104.5') is a commercial radio station.
  Fact 0.1: KKVU is licensed to Stevensville, Montana.
  Fact 0.2: KKVU serves the Missoula, Montana area.
  Fact 0.3: KKVU is owned by Simmons Media Ventures, LLC.
  Fact 0.4: KKVU is owned through licensee Missoula Broadcasting Company, LLC.
  Fact 0.5: KKVU airs an Adult Top 40 music format.
Sentence 1: Stevensville is a village in Berrien County in the U.S. state of Michigan. The village lies within Lincoln Township. The population was 1,142 at the 2010 census.
  Fact 1.0: Stevensville is a village in Berrien County in the U.S. state of Michigan.
  Fact 1.1: Stevensville lies within Lincoln Township.
  Fact 1.2: The population of Stevensville was 1,142 at the 2010 census.

Retrieved items:
<item 1>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 1>

<item 2>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 2>

<item 3>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 3>

<item 4>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 4>

<item 5>
WCNV
WCNV is a Public Radio formatted broadcast radio station licensed to Heathsville, Virginia, serving the Kilmarnock/Warsaw area. WCNV is owned and operated by
Commonwealth Public Broadcasting Corporation and is a repeater station of WCVE-FM.
</item 5>

<item 6>
KFRU
KFRU (1400 AM) is a radio station located in Columbia, Missouri, broadcasting with 1 kW of power. Its programming format consists primarily of news, talk and
sports. The station is licensed to Cumulus Media.
</item 6>

<item 7>
CFVS-DT
CFVS-DT (branded on-air as V Abitibi-Témiscamingue) is a French language television station affiliated with V, serving Quebec's Abitibi-Témiscamingue region
that is licensed to Val-d'Or, Quebec, Canada. It broadcasts a digital signal on UHF channel 15 (or virtual channel 25.1 via PSIP) from a transmitter near Route
Québec Lithium in La Corne, and operates a rebroadcaster in Rouyn-Noranda (CFVS-DT-1) on UHF channel 20. Both transmitters flash-cut to digital on September 1,
2011.
</item 7>

<item 8>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 8>

<item 9>
KQSC
KQSC (1530 AM) is a radio station licensed to broadcast from Colorado Springs, Colorado, United States, with a daytime power of 15,000 watts, and can be heard
by day from the outskirts of Denver to the state's border with New Mexico.
</item 9>

<item 10>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 10>
=== END ITEM id=66fa0bc373ead48a ===

=== ITEM id=4003ec8a3ec16080 ===
Gold sentences and facts:
Sentence 0: Hank Moonjean died from pancreatic cancer at his Hollywood Hills residence on October 7, 2012, at the age of 82. He was survived by his partner of 53 years, Bradley Bennett.
  Fact 0.0: Hank Moonjean died from pancreatic cancer.
  Fact 0.1: Hank Moonjean died at his Hollywood Hills residence on October 7, 2012.
  Fact 0.2: Hank Moonjean was 82 years old when he died.
  Fact 0.3: Hank Moonjean was survived by his partner of 53 years, Bradley Bennett.
Sentence 1: The Rehabilitation Center at Hollywood Hills was a private nursing home located in Hollywood, Florida, United States with 152 beds. It was owned by Jack Michel and affiliated with Larkin Community Hospital. It was acquired by Hollywood Property Investments in 2015.
  Fact 1.0: The Rehabilitation Center at Hollywood Hills was a private nursing home.
  Fact 1.1: The Rehabilitation Center at Hollywood Hills was located in Hollywood, Florida, United States.
  Fact 1.2: The Rehabilitation Center at Hollywood Hills had 152 beds.
  Fact 1.3: The Rehabilitation Center at Hollywood Hills was owned by Jack Michel.
  Fact 1.4: The Rehabilitation Center at Hollywood Hills was affiliated with Larkin Community Hospital.
  Fact 1.5: The Rehabilitation Center at Hollywood Hills was acquired by Hollywood Property Investments in 2015.

Retrieved items:
<item 1>
Boomhauer
Jeffrey Dexter ``Jeff ''Boomhauer III, commonly referred to as Boomhauer, is a fictional character in the Fox animated series King of the Hill. The character is
voiced by series creator Mike Judge, and is best known for his fast - paced voice and nearly incomprehensible speech.
</item 1>

<item 2>
The Rehabilitation Center at Hollywood Hills
The Rehabilitation Center at Hollywood Hills was a private nursing home located in Hollywood, Florida, United States with 152 beds. It was owned by Jack Michel
and affiliated with Larkin Community Hospital. It was acquired by Hollywood Property Investments in 2015.
</item 2>

<item 3>
Hank Schrader
Hank visits Saul's bodyguard Huell (Lavell Crawford) and manipulates him into believing that Walt has put a hit on him. Huell confesses that he and his partner
Kuby (Bill Burr) helped move Walt's money from a storage unit with a rental van, but that he does not know where Walt hid it. Hank then checks with the rental
company to learn that the van no longer has GPS. Hoping to learn the money's whereabouts, Hank and Jesse devise a plan to trick Walt. Jesse calls Walt claiming
that he has found the money and threatens to burn it if he does n't meet with him. Hank and Jesse follow Walt to the money's location via the cell phone signal.
Upon seeing that nobody is there, Walt realizes that Jesse has tricked him and calls his associate Jack Welker (Michael Bowen), telling him to bring his gang of
neo-Nazis to kill Jesse. He calls off the hit when he sees Hank and Gomez are accompanying Jesse. Walt gives himself up and lets Hank arrest him. When Jack's
crew arrive, a gunfight erupts in which Gomez is killed and Hank is wounded.
</item 3>

<item 4>
Hank Schrader
Walt begs Jack to spare Hank, offering him $80 million in exchange for his brother - in - law's life. Hank refuses to beg for his life, however, and asks how
such an intelligent man as Walt could be too naive to see that Jack had already made his decision. Hank then tells Jack to do what he has to do, at which point
Jack shoots him in the head, killing him.
</item 4>

<item 5>
The Good Place
When Shawn returns and unexpectedly declares the experiment a success (due to Michael's fake reports), he orders the humans to be brought to the real Bad Place
and the neighborhood destroyed. He also promotes Michael to higher management. The group escapes with Michael's help, and they attempt to get to the Good Place
by appealing to an entity known as the ``Judge ''(Maya Rudolph), who had once created a`` Medium Place'' for exactly one person. When Michael reveals that the
Judge resides in a separate space that can only be reached by a portal in the Bad Place, the group ventures through the Bad Place offices to find it. They make
it to the portal, and Michael sacrifices himself for the others, allowing himself to be captured by Shawn.
</item 5>

<item 6>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 6>

<item 7>
Medical Center of the Rockies
Medical Center of the Rockies, located in Loveland, Colorado, is the sister hospital of Poudre Valley Hospital in Fort Collins, Colorado. Both are operated by
UCHealth. The hospital is home to a regional heart center where open heart surgery is performed; a regional neurosciences center that cares for victims of head
and back injury, stroke, spinal cord and nervous system diseases, as well as several neurosurgical intensive care beds.
</item 7>

<item 8>
Hank Voight
In ``Start Digging '', Hank is offered a meritorious promotion to Lieutenant by Commander Emma Crowley (Barbara Eve Harris) and the CPD brass as part of the new
Chicago Police Superintendent's reorganization of the department that includes getting officers like him off the streets. However, before Hank could either
accept or decline the promotion, his son Justin was assaulted and later died of his injuries, causing Hank to go on a revenge mission using whatever means
necessary to find Justin's murderer. He takes the murderer to the silos, he makes him dig a hole and then kills him.
</item 8>

<item 9>
James Hemming
James Hemming died in Kingston Hospital, Kingston upon Thames, leaving an estate worth £1,615,879 net. Beneficiaries from his will included Oxfam, National
Children's Bureau, Amnesty International UK, Friends of the Earth, World Wide Fund for Nature, Greenpeace, Cancer Research Campaign, British Humanist
Association, Arthritis and Rheumatism Council, Unicef, and the Adlerian Society for Individual Psychology.
</item 9>

<item 10>
Hank Moonjean
Hank Moonjean died from pancreatic cancer at his Hollywood Hills residence on October 7, 2012, at the age of 82. He was survived by his partner of 53 years,
Bradley Bennett.
</item 10>
=== END ITEM id=4003ec8a3ec16080 ===

=== ITEM id=752d7a49e2358af3 ===
Gold sentences and facts:
Sentence 0: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 0.0: Serbian (српски / srpski) is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 0.1: Serbian is pronounced [sr̩̂pskiː].
  Fact 0.2: Serbian is the official language of Serbia.
  Fact 0.3: Serbian is co-official in the territory of Kosovo.
  Fact 0.4: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 0.5: Serbian is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population.
  Fact 0.6: Serbian is a recognized minority language in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
Sentence 1: Slavko Šurdonja (1 October 1912 in Sušak – 8 January 1943 in Belgrade) was a Croatian, Yugoslav international, football player.
  Fact 1.0: Slavko Šurdonja was born on 1 October 1912 in Sušak.
  Fact 1.1: Slavko Šurdonja died on 8 January 1943 in Belgrade.
  Fact 1.2: Slavko Šurdonja was a Croatian football player.
  Fact 1.3: Slavko Šurdonja was a Yugoslav international football player.
Sentence 2: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia. The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
  Fact 2.0: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film.
  Fact 2.1: The film Belgrade was directed by Boris Malagurski.
  Fact 2.2: The film Belgrade is about Belgrade, the capital of Serbia.
  Fact 2.3: The film Belgrade had its world premiere on 19 October 2013 at Sava Centar in Belgrade.
  Fact 2.4: The film Belgrade was aired on Radio Television Serbia on 20 October 2014.
Sentence 3: Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of their time in political debates,advertisements and political parties programs.
  Fact 3.0: Media in Pristina followed all elections held in Kosova.
  Fact 3.1: Media had a great impact noted in the Kosova local elections of 2013.
  Fact 3.2: In the 2013 Kosova local elections, media dedicated most of their time to political debates, advertisements and political parties' programs.

Retrieved items:
<item 1>
Ciril Cvetko
Cvetko was born in Vučja Vas near Ljutomer in northeastern Slovenia in 1920. He studied music at the Ljubljana Academy of Music and graduated in 1948. He also
completed graduate studies in Prague and Paris. He worked at Triglav Film, the Slovene National Theatre Opera and Ballet Company, and the Slovenian Philharmonic
Orchestra. He died in Ljubljana in 1999.
</item 1>

<item 2>
San Marino–Serbia relations
San Marino has an embassy in Belgrade while Serbia covers San Marino from an embassy in Rome. The Ambassador of San Marino to Serbia is Ubaldo Livolsi. The
Ambassador of Serbia to Italy accredited on non-residential basis to San Marino is Sanda Rašković Ivić. Ambassador Livolsi presented his Letters of Credence on
February 2, 2005.
</item 2>

<item 3>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 3>

<item 4>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 4>

<item 5>
Yugoslavia at the Olympics
Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to
compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations
(Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer
Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous
province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
</item 5>

<item 6>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 6>

<item 7>
Slavko Šurdonja
Slavko Šurdonja (1 October 1912 in Sušak – 8 January 1943 in Belgrade) was a Croatian, Yugoslav international, football player.
</item 7>

<item 8>
Dialect
The classification of speech varieties as dialects or languages and their relationship to other varieties of speech can be controversial and the verdicts
inconsistent. English and Serbo-Croatian illustrate the point. English and Serbo-Croatian each have two major variants (British and American English, and
Serbian and Croatian, respectively), along with numerous other varieties. For political reasons, analyzing these varieties as "languages" or "dialects" yields
inconsistent results: British and American English, spoken by close political and military allies, are almost universally regarded as dialects of a single
language, whereas the standard languages of Serbia and Croatia, which differ from each other to a similar extent as the dialects of English, are being treated
by some linguists from the region as distinct languages, largely because the two countries oscillate from being brotherly to being bitter enemies. (The
Serbo-Croatian language article deals with this topic much more fully.)
</item 8>

<item 9>
Josip Broz Tito
Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 –
the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern
Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a
massive celebration.
</item 9>

<item 10>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 10>

<item 11>
Slavs
The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003),
later Serbia and Montenegro (2003–2006).
</item 11>

<item 12>
Serbo-Croatian
Like most Slavic languages, there are mostly three genders for nouns: masculine, feminine, and neuter, a distinction which is still present even in the plural
(unlike Russian and, in part, the Čakavian dialect). They also have two numbers: singular and plural. However, some consider there to be three numbers (paucal
or dual, too), since (still preserved in closely related Slovene) after two (dva, dvije/dve), three (tri) and four (četiri), and all numbers ending in them
(e.g. twenty-two, ninety-three, one hundred four) the genitive singular is used, and after all other numbers five (pet) and up, the genitive plural is used.
(The number one [jedan] is treated as an adjective.) Adjectives are placed in front of the noun they modify and must agree in both case and number with it.
</item 12>

<item 13>
When You Hear the Bells
When You Hear the Bells () is a 1969 Croatian war film directed by Antun Vrdoljak. It was entered into the 6th Moscow International Film Festival where it won a
Silver Prize.
</item 13>

<item 14>
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 14>

<item 15>
Operation Storm
The HV was supported by the Croatian special police advancing from the Velebit Mountain, and the ARBiH located in the Bihać pocket, in the Army of the Republic
of Serb Krajina's (ARSK) rear. The battle, launched to restore Croatian control of of territory, representing 18.4% of the territory it claimed, and Bosnian
control of Western Bosnia, was the largest European land battle since the Second World War. Operation Storm commenced at dawn on 4 August 1995 and was declared
complete on the evening of 7 August, despite significant mopping-up operations against pockets of resistance lasting until 14 August.
</item 15>

<item 16>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 16>

<item 17>
Kranj railway station
Kranj railway station () is the railway station in Kranj, the third largest municipality and fourth largest city in Slovenia. The station is located on the
railway line between Ljubljana, the capital city of Slovenia, and Villach, Austria.
</item 17>

<item 18>
The White Suit
The White Suit () is a 1999 Serbian language film directed by Lazar Ristovski. It was a co-production between the United Kingdom and Federal Republic of
Yugoslavia. It was Yugoslavia's official Best Foreign Language Film submission at the 72nd Academy Awards, but did not manage to receive a nomination.
</item 18>

<item 19>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 19>

<item 20>
Donja Borina
Donja Borina () is a village in Serbia. It is situated in the Mali Zvornik municipality, in the Mačva District of Central Serbia. The village has a Serb ethnic
majority and its population was 1,731 in 2002.
</item 20>
=== END ITEM id=752d7a49e2358af3 ===

=== ITEM id=b95f473d87932534 ===
Gold sentences and facts:
Sentence 0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats. Republicans defeated five Democratic incumbents:
  Fact 0.0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015
  Fact 0.1: The Republicans had not controlled the Senate since January 2007
  Fact 0.2: The Republicans needed a net gain of at least six seats to obtain a majority
  Fact 0.3: The Republicans held all of their seats
  Fact 0.4: The Republicans gained nine Democratic-held seats
  Fact 0.5: Republicans defeated five Democratic incumbents
Sentence 1: Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office. The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
  Fact 1.0: Truman was Vice President under President Franklin D. Roosevelt
  Fact 1.1: Truman was thrust into the presidency following Roosevelt's death
  Fact 1.2: Truman did not garner the same support as the deceased president
  Fact 1.3: Democrats had controlled Congress since 1931, for 16 years
  Fact 1.4: Roosevelt had been elected to a record four terms in office
  Fact 1.5: The 1946 election resulted in Republicans picking up 55 seats to win majority control
  Fact 1.6: Joseph William Martin, Jr., Republican of Massachusetts, became Speaker of the House
  Fact 1.7: Joseph William Martin, Jr. exchanged places with Sam Rayburn, Democrat of Texas
  Fact 1.8: Sam Rayburn became the new Minority Leader
  Fact 1.9: The Democratic defeat was the largest since they were trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power
Sentence 2: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure. The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution: ``Each House may determine the rules of its proceedings... ''
  Fact 2.0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate
  Fact 2.1: The Standing Rules of the Senate govern the Senate's procedure
  Fact 2.2: The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution
  Fact 2.3: Article One, Section 5 of the United States Constitution states: 'Each House may determine the rules of its proceedings...'

Retrieved items:
<item 1>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 1>

<item 2>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 2>

<item 3>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 3>

<item 4>
2008 United States Senate elections
Going into these elections, the Senate consisted of 49 Democrats, 49 Republicans, and two Independents who caucused with the Democrats, giving the Democratic
caucus the slightest 51 - 49 majority. Of the seats up for election in 2008, 23 were held by Republicans and 12 by Democrats. The Republicans, who openly
conceded early on that they would n't be able to regain the majority in 2008, lost eight seats. This election was the second cycle in a row in which no seats
switched from Democratic to Republican. In addition, this was the largest Democratic Senate gain since 1986, when they also won eight seats. These elections
marked the first time since 1964 in which a Democratic presidential candidate won the White House with Senate coattails. Finally, 2008 was the first
presidential election year since 1948 in which Senate Class 2 saw net gains for the winning presidential candidate's party.
</item 4>

<item 5>
114th United States Congress
The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States
Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of
Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the
109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the
71st Congress of 1929 -- 1931.
</item 5>

<item 6>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 6>

<item 7>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 7>

<item 8>
2002 United States House of Representatives elections
The Elections for the United States House of Representatives on 5 November 2002 was in the middle of President George W. Bush's first term. Although it was a
midterm election, the Republican Party gained a net eight seats, solidifying their majority. Together with gains made in the Senate, it was one of the few
mid-term elections that the party in control of the White House increased their number of seats in the House (the other such mid-term elections were in 1934 and
1998).
</item 8>

<item 9>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 9>

<item 10>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 10>
=== END ITEM id=b95f473d87932534 ===

=== ITEM id=9eb350587076c1e3 ===
Gold sentences and facts:
Sentence 0: The Crucifixion is a life sized painting by the Venetian artist Titian, completed in 1558 and presently hanging in the sanctuary of the church of San Domenico, Ancona. Jesus Christ is shown crucified, with Saint Mary and Saint John standing either side of the cross in the "Stabat Mater" tradition. The kneeling figure is of Saint Dominic. The canvas was completed during Titian's fifth decade of painting, and is one of the works marking a shift toward his extensive exploration of tragedy and human suffering.
  Fact 0.0: The Crucifixion is a life sized painting by the Venetian artist Titian.
  Fact 0.1: The Crucifixion was completed in 1558.
  Fact 0.2: The Crucifixion is presently hanging in the sanctuary of the church of San Domenico, Ancona.
  Fact 0.3: In The Crucifixion, Jesus Christ is shown crucified.
  Fact 0.4: In The Crucifixion, Saint Mary and Saint John stand either side of the cross in the 'Stabat Mater' tradition.
  Fact 0.5: The kneeling figure in The Crucifixion is Saint Dominic.
  Fact 0.6: The canvas of The Crucifixion was completed during Titian's fifth decade of painting.
  Fact 0.7: The Crucifixion is one of the works marking a shift toward Titian's extensive exploration of tragedy and human suffering.
Sentence 1: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 1.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 1.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 1.2: The Black Death ravaged Europe for three years before it continued on into Russia.
  Fact 1.3: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 1.4: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 1.5: The London plague epidemics reduced London's population by 10 to 30% during those years.
  Fact 1.6: Over 10% of Amsterdam's population died in 1623–25.
  Fact 1.7: Over 10% of Amsterdam's population died in 1635–36, 1655, and 1664.
  Fact 1.8: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 1.9: The plague of 1576–77 killed 50,000 in Venice.
  Fact 1.10: The plague of 1576–77 in Venice killed almost a third of the population.
  Fact 1.11: Late outbreaks in central Europe included the Italian Plague of 1629–1631.
  Fact 1.12: The Italian Plague of 1629–1631 is associated with troop movements during the Thirty Years' War.
  Fact 1.13: Late outbreaks in central Europe included the Great Plague of Vienna in 1679.
  Fact 1.14: Over 60% of Norway's population died in 1348–50.
  Fact 1.15: The last plague outbreak ravaged Oslo in 1654.
Sentence 2: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 2.0: The Martyrdom of Saint Lawrence is a 1558 painting by Titian.
  Fact 2.1: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 2.2: The Martyrdom of Saint Lawrence impressed Philip II of Spain.
  Fact 2.3: Philip II of Spain commissioned a second version of The Martyrdom of Saint Lawrence in 1567.
  Fact 2.4: The second version was commissioned for the basilica at El Escorial.

Retrieved items:
<item 1>
Black Death
The Black Death is thought to have originated in the arid plains of Central Asia, where it then travelled along the Silk Road, reaching Crimea by 1343. From
there, it was most likely carried by Oriental rat fleas living on the black rats that were regular passengers on merchant ships. Spreading throughout the
Mediterranean and Europe, the Black Death is estimated to have killed 30 -- 60% of Europe's total population. In total, the plague may have reduced the world
population from an estimated 450 million down to 350 -- 375 million in the 14th century. The world population as a whole did not recover to pre-plague levels
until the 17th century. The plague recurred occasionally in Europe until the 19th century.
</item 1>

<item 2>
Crucifixion of Jesus
The consensus of modern scholarship is that the New Testament accounts represent a crucifixion occurring on a Friday, but a Thursday or Wednesday crucifixion
have also been proposed. Some scholars explain a Thursday crucifixion based on a "double sabbath" caused by an extra Passover sabbath falling on Thursday dusk
to Friday afternoon, ahead of the normal weekly Sabbath. Some have argued that Jesus was crucified on Wednesday, not Friday, on the grounds of the mention of
"three days and three nights" in Matthew before his resurrection, celebrated on Sunday. Others have countered by saying that this ignores the Jewish idiom by
which a "day and night" may refer to any part of a 24-hour period, that the expression in Matthew is idiomatic, not a statement that Jesus was 72 hours in the
tomb, and that the many references to a resurrection on the third day do not require three literal nights.
</item 2>

<item 3>
Crucifixion of Jesus
The assumption of the use of a two-beamed cross does not determine the number of nails used in the crucifixion and some theories suggest three nails while
others suggest four nails. However, throughout history larger numbers of nails have been hypothesized, at times as high as 14 nails. These variations are also
present in the artistic depictions of the crucifixion. In the Western Church, before the Renaissance usually four nails would be depicted, with the feet side by
side. After the Renaissance most depictions use three nails, with one foot placed on the other. Nails are almost always depicted in art, although Romans
sometimes just tied the victims to the cross. The tradition also carries to Christian emblems, e.g. the Jesuits use three nails under the IHS monogram and a
cross to symbolize the crucifixion.
</item 3>

<item 4>
Crucifixion of Jesus
In Mark 15:25 crucifixion takes place at the third hour (9 a.m.) and Jesus' death at the ninth hour (3 p.m.). However, in John 19:14 Jesus is still before
Pilate at the sixth hour. Scholars have presented a number of arguments to deal with the issue, some suggesting a reconciliation, e.g., based on the use of
Roman timekeeping in John but not in Mark, yet others have rejected the arguments. Several notable scholars have argued that the modern precision of marking the
time of day should not be read back into the gospel accounts, written at a time when no standardization of timepieces, or exact recording of hours and minutes
was available, and time was often approximated to the closest three-hour period.
</item 4>

<item 5>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 5>

<item 6>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 6>

<item 7>
Black Death
The most widely accepted estimate for the Middle East, including Iraq, Iran and Syria, during this time, is for a death rate of about a third. The Black Death
killed about 40% of Egypt's population. Half of Paris's population of 100,000 people died. In Italy, the population of Florence was reduced from 110–120
thousand inhabitants in 1338 down to 50 thousand in 1351. At least 60% of the population of Hamburg and Bremen perished, and a similar percentage of Londoners
may have died from the disease as well. Interestingly while contemporary reports account of mass burial pits being created in response to the large numbers of
dead, recent scientific investigations of a burial pit in Central London found well-preserved individuals to be buried in isolated, evenly spaced graves,
suggesting at least some pre-planning and Christian burials at this time. Before 1350, there were about 170,000 settlements in Germany, and this was reduced by
nearly 40,000 by 1450.
</item 7>

<item 8>
Crucifixion (Titian)
The Crucifixion is a life sized painting by the Venetian artist Titian, completed in 1558 and presently hanging in the sanctuary of the church of San Domenico,
Ancona. Jesus Christ is shown crucified, with Saint Mary and Saint John standing either side of the cross in the "Stabat Mater" tradition. The kneeling figure
is of Saint Dominic. The canvas was completed during Titian's fifth decade of painting, and is one of the works marking a shift toward his extensive exploration
of tragedy and human suffering.
</item 8>

<item 9>
Crucifixion of Jesus
Calvary as an English name for the place is derived from the Latin word for skull (calvaria), which is used in the Vulgate translation of "place of a skull",
the explanation given in all four Gospels of the Aramaic word Gûlgaltâ which was the name of the place where Jesus was crucified. The text does not indicate why
it was so designated, but several theories have been put forward. One is that as a place of public execution, Calvary may have been strewn with the skulls of
abandoned victims (which would be contrary to Jewish burial traditions, but not Roman). Another is that Calvary is named after a nearby cemetery (which is
consistent with both of the proposed modern sites). A third is that the name was derived from the physical contour, which would be more consistent with the
singular use of the word, i.e., the place of "a skull". While often referred to as "Mount Calvary", it was more likely a small hill or rocky knoll.
</item 9>

<item 10>
Black Death
In 1348, the plague spread so rapidly that before any physicians or government authorities had time to reflect upon its origins, about a third of the European
population had already perished. In crowded cities, it was not uncommon for as much as 50% of the population to die. The disease bypassed some areas, and the
most isolated areas were less vulnerable to contagion. Monks and priests were especially hard hit since they cared for victims of the Black Death.
</item 10>
=== END ITEM id=9eb350587076c1e3 ===
