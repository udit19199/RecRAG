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

=== ITEM id=b4aeffe2fc22b1fc ===
Gold sentences and facts:
Sentence 0: "Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
  Fact 0.0: "Dunn Dunn" was produced by Born Immaculate and DJ Pooh.
  Fact 0.1: "Dunn Dunn" is the second single from Shawty Lo's debut solo album, "Units in the City".
  Fact 0.2: Part of Shawty Lo's third single, "Foolish," is played at the end of "Dunn Dunn".
  Fact 0.3: At the end of the "Dunn Dunn" video, "to be continued" is seen on the screen.
Sentence 1: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 1.0: In 1864, as feared by Jeremy F. Gilmer, Atlanta became the target of a major Union invasion.
  Fact 1.1: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 1.2: The battles included the Battle of Peachtree Creek, the Battle of Atlanta, the Battle of Ezra Church, and the Battle of Jonesboro.
  Fact 1.3: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 1.4: Hood evacuated Atlanta after a five-week siege mounted by Union Gen. William Sherman.
  Fact 1.5: On September 1, 1864, Hood ordered all public buildings and possible Confederate assets destroyed.
Sentence 2: The story opens with a brief first - person account of the funeral of Emily Grierson, an elderly Southern woman whose funeral is the obligation of their small town. It then proceeds in a non-linear fashion to the narrator's recollections of Emily's archaic and increasingly strange behavior throughout the years. Emily is a member of a family of the antebellum Southern aristocracy. After the Civil War, the family falls into hard times. She and her father, the last two of the clan, continue to live as if in the past; Emily's father refuses for her to marry. Her father dies when Emily is about the age of 30, which takes her by surprise. She refuses to give up his corpse, and the townspeople write it off as her grieving process. The townspeople pity Emily not only after her father's death, but also during his life when he would n't let Emily marry.
  Fact 2.0: The story opens with a brief first-person account of the funeral of Emily Grierson.
  Fact 2.1: Emily Grierson was an elderly Southern woman.
  Fact 2.2: Emily's funeral is the obligation of their small town.
  Fact 2.3: The story then proceeds in a non-linear fashion to the narrator's recollections of Emily's archaic and increasingly strange behavior throughout the years.
  Fact 2.4: Emily is a member of a family of the antebellum Southern aristocracy.
  Fact 2.5: After the Civil War, the family fell into hard times.
  Fact 2.6: Emily and her father were the last two of the clan.
  Fact 2.7: Emily and her father continued to live as if in the past.
  Fact 2.8: Emily's father refused for her to marry.
  Fact 2.9: Emily's father died when Emily was about the age of 30.
  Fact 2.10: His death took Emily by surprise.
  Fact 2.11: Emily refused to give up his corpse.
  Fact 2.12: The townspeople wrote off her refusal as her grieving process.
  Fact 2.13: The townspeople pity Emily after her father's death.
  Fact 2.14: The townspeople also pitied Emily during his life, when he would not let Emily marry.
Sentence 3: The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L. The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
  Fact 3.0: The discography is of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia.
  Fact 3.1: Shawty Lo embarked on his career with the Southern hip hop group D4L.
  Fact 3.2: The discography consists of one studio album.
  Fact 3.3: The discography consists of one posthumous album.
  Fact 3.4: The discography consists of 15 mixtapes.
  Fact 3.5: The discography consists of 20 singles, including 12 as a featured artist.

Retrieved items:
<item 1>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 1>

<item 2>
Loew's Grand Theatre
Loew's Grand Theater, originally DeGive's Grand Opera House, was a movie theater at the corner of Peachtree and Forsyth Streets in downtown Atlanta, Georgia, in
the United States. It was most famous as the site of the 1939 premiere of "Gone with the Wind", which was attended by the stars of the film, except for the
African Americans who appeared in it, who were also excluded from the souvenir program. (They were to be segregated and be in the "colored-only" regions if they
were to be present in the theaters at all.)
</item 2>

<item 3>
Atlanta in the American Civil War
In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the
scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro.
On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public
buildings and possible Confederate assets destroyed.
</item 3>

<item 4>
Parker F. Dunn
Parker F. Dunn (August 8, 1890 – October 23, 1918) was an American soldier serving in the United States Army during World War I who received the Medal of Honor
for bravery.
</item 4>

<item 5>
Shawty Lo discography
The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L.
The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
</item 5>

<item 6>
A Rose for Emily
The story opens with a brief first - person account of the funeral of Emily Grierson, an elderly Southern woman whose funeral is the obligation of their small
town. It then proceeds in a non-linear fashion to the narrator's recollections of Emily's archaic and increasingly strange behavior throughout the years. Emily
is a member of a family of the antebellum Southern aristocracy. After the Civil War, the family falls into hard times. She and her father, the last two of the
clan, continue to live as if in the past; Emily's father refuses for her to marry. Her father dies when Emily is about the age of 30, which takes her by
surprise. She refuses to give up his corpse, and the townspeople write it off as her grieving process. The townspeople pity Emily not only after her father's
death, but also during his life when he would n't let Emily marry.
</item 6>

<item 7>
South Bronx
The phrase ``The Bronx is burning, ''attributed to Howard Cosell during Game 2 of the 1977 World Series featuring the New York Yankees and Los Angeles Dodgers,
refers to the arson epidemic caused by the total economic collapse of the South Bronx during the 1970s. During the game, as ABC switched to a generic helicopter
shot of the exterior of Yankee Stadium, an uncontrolled fire could clearly be seen burning in the ravaged South Bronx surrounding the park, leading Cosell to
intone,`` There it is, ladies and gentlemen, the Bronx is burning.''
</item 7>

<item 8>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 8>

<item 9>
Col. Crawford Burn Site Monument
The Colonel Crawford Burn Site Monument is a war monument in rural Wyandot County, Ohio, United States. Placed in the 1870s, it commemorates the death by
burning of Colonel William Crawford during the concluding years of the American Revolution. The stone monument itself was long the subject of local interest,
and it has been named a historic site.
</item 9>

<item 10>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 10>
=== END ITEM id=b4aeffe2fc22b1fc ===

=== ITEM id=f6b99962cec4ec9d ===
Gold sentences and facts:
Sentence 0: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 0.0: The Definitive Collection is a 1997 greatest hits compilation album
  Fact 0.1: The Definitive Collection compiles all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen
  Fact 0.2: The Definitive Collection features five hits by the Raspberries, a power pop group Eric Carmen led in the early 1970s
  Fact 0.3: The Definitive Collection contains Eric Carmen's versions of two major hits he wrote for Shaun Cassidy
  Fact 0.4: The Definitive Collection contains two popular songs from the movie Dirty Dancing
  Fact 0.5: The Definitive Collection contains Eric Carmen's greatest hit, 'All By Myself'
Sentence 1: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 1.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States
  Fact 1.1: The population of Cleveland, North Carolina was 871 at the 2010 census
Sentence 2: ``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987). The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top 100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
  Fact 2.0: 'Hungry Eyes' is a song performed by American artist Eric Carmen
  Fact 2.1: Eric Carmen is a former member of the band Raspberries
  Fact 2.2: 'Hungry Eyes' was featured in the film Dirty Dancing (1987)
  Fact 2.3: 'Hungry Eyes' was recorded at Beachwood Studios in Beachwood, Ohio in 1987
  Fact 2.4: 'Hungry Eyes' peaked at number 4 on the Billboard Hot 100 chart
  Fact 2.5: 'Hungry Eyes' peaked at number 3 on the Cash Box Top 100 in 1988
  Fact 2.6: 'Hungry Eyes' is a power ballad
  Fact 2.7: 'Hungry Eyes' was not released commercially in the UK
  Fact 2.8: 'Hungry Eyes' peaked at number 82 in the UK in January 1988
  Fact 2.9: 'Hungry Eyes' charted in the UK purely on import sales
Sentence 3: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 3.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina
  Fact 3.1: Gold Hill is near the Cabarrus County line
  Fact 3.2: Gold Hill is situated near the Yadkin River
  Fact 3.3: Gold Hill is served by U.S. Highway 52 and Old Beatty Ford Road
  Fact 3.4: Gold was found in Gold Hill, a small town outside Salisbury, in the 19th century

Retrieved items:
<item 1>
Never Gonna Fall in Love Again
"Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's
self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song
reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
</item 1>

<item 2>
Change of Heart (Eric Carmen album)
Change of Heart is a 1978 album by Eric Carmen. It was his third solo LP, and reached #137 on the "Billboard" album chart.
</item 2>

<item 3>
Dirty Dancing
"Dirty Dancing" is based in large part on screenwriter Eleanor Bergstein's own childhood: she is the younger daughter of a Jewish doctor from New York and had
spent summers with her family in the Catskills where she participated in "Dirty Dancing" competitions; she was also nicknamed "Baby" herself as a girl. In 1980,
Bergstein wrote a screenplay for the Michael Douglas film, "It's My Turn", however the producers cut an erotic dancing scene from the script, prompting her to
conceive a new story that took inspiration from her youth dance competitions. In 1984, she pitched the idea to MGM executive Eileen Miselle, who liked it and
teamed Bergstein with producer Linda Gottlieb. They set the film in 1963, with the character of Baby based on Bergstein's own life and the character of Johnny
based on the stories of Michael Terrace, a dance instructor whom Bergstein met in the Catskills in 1985 while she was researching the story. She finished the
script in November 1985, but management changes at MGM put the script into turnaround, or limbo.
</item 3>

<item 4>
Linndale, Ohio
Linndale is the smallest village in Cuyahoga County, Ohio, United States. It is landlocked, surrounded by the cities of Cleveland and Brooklyn. According to the
2010 census, the village achieved the second highest growth rate in Cuyahoga County: 53% as the population increased from 117 to 179, although the last house
was built in 1968 and there are only 37 residential addresses.
</item 4>

<item 5>
The Devil Went Down to Georgia
The song is written in the key of D minor. Vassar Clements originally wrote the basic melody an octave lower, in a tune called ``Lonesome Fiddle Blues
''released on Clements' self - titled 1975 album on which Charlie Daniels played guitar. The Charlie Daniels Band moved it up an octave and put words to it. The
song's verses are closer to being spoken rather than sung (i.e., recitation), and tell the story of a boy named Johnny, in a variant on the classic deal with
the Devil. The performances of Satan and Johnny are played as instrumental bridges. The song was the band's biggest hit, reaching number three on the Billboard
Hot 100. It is featured in the 1980 film Urban Cowboy, whose choreographer, Patsy Swayze, claims that she set the song's tempo.`` How fast can you dance it?''
Daniels asked. ``How fast can you play it? ''Swayze replied, but considering that the song was recorded in December 1978 and Urban Cowboy was filmed in 1979, it
would have been impossible for Swayze to set the recorded song's tempo.
</item 5>

<item 6>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 6>

<item 7>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 7>

<item 8>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 8>

<item 9>
Up Where We Belong
``Up Where We Belong ''is a song written by Jack Nitzsche, Buffy Sainte - Marie and Will Jennings that was recorded by Joe Cocker and Jennifer Warnes for the
1982 film An Officer and a Gentleman. It reached record stores in July of that year to coincide with the release of the film. The song is about the belief that
love can withstand the struggles of a relationship and make it stronger.
</item 9>

<item 10>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 10>
=== END ITEM id=f6b99962cec4ec9d ===

=== ITEM id=86074191b4dcab03 ===
Gold sentences and facts:
Sentence 0: On 6 December 2017, US President Donald Trump said that he would recognise Jerusalem as Israel's capital and begin the process of moving the embassy from Tel Aviv to Jerusalem. This was a departure from previous Security Council resolutions and prevailing international norms (where no state either recognises Jerusalem as a national capital nor has an embassy there).
  Fact 0.0: On 6 December 2017, US President Donald Trump said he would recognise Jerusalem as Israel's capital.
  Fact 0.1: Trump said he would begin the process of moving the embassy from Tel Aviv to Jerusalem.
  Fact 0.2: The 6 December 2017 statement was a departure from previous Security Council resolutions.
  Fact 0.3: The 6 December 2017 statement was a departure from prevailing international norms.
  Fact 0.4: Under prevailing international norms, no state recognises Jerusalem as a national capital.
  Fact 0.5: Under prevailing international norms, no state has an embassy in Jerusalem.
Sentence 1: In 634, Abu Bakr died and was succeeded by Umar, who continued his own war of conquest. In May 636, Emperor Heraclius launched a major expedition to regain the lost territory, but his army was defeated decisively at the Battle of Yarmouk in August 636. Thereafter, Abu Ubaidah, the Muslim commander - in - chief of the Rashidun army in Syria, held a council of war in early October 636 to discuss future plans. Opinions of objectives varied between the coastal city of Caesarea and Jerusalem. Abu Ubaidah could see the importance of both these cities, which had resisted all Muslim attempts at capture. Unable to decide on the matter, he wrote to Caliph Umar for instructions. In his reply, the caliph ordered them to capture the latter. Accordingly, Abu Ubaidah marched towards Jerusalem from Jabiya, with Khalid ibn Walid and his mobile guard leading the advance. The Muslims arrived at Jerusalem around early November, and the Byzantine garrison withdrew into the fortified city.
  Fact 1.0: In 634, Abu Bakr died and was succeeded by Umar.
  Fact 1.1: Umar continued his own war of conquest.
  Fact 1.2: In May 636, Emperor Heraclius launched a major expedition to regain the lost territory.
  Fact 1.3: Heraclius's army was decisively defeated at the Battle of Yarmouk in August 636.
  Fact 1.4: In early October 636, Abu Ubaidah, the Muslim commander-in-chief of the Rashidun army in Syria, held a council of war to discuss future plans.
  Fact 1.5: Opinions on objectives at the council varied between the coastal city of Caesarea and Jerusalem.
  Fact 1.6: Abu Ubaidah could see the importance of both Caesarea and Jerusalem.
  Fact 1.7: Both Caesarea and Jerusalem had resisted all Muslim attempts at capture.
  Fact 1.8: Unable to decide on the matter, Abu Ubaidah wrote to Caliph Umar for instructions.
  Fact 1.9: In his reply, the caliph ordered them to capture Jerusalem (the latter).
  Fact 1.10: Abu Ubaidah marched towards Jerusalem from Jabiya.
  Fact 1.11: Khalid ibn Walid and his mobile guard led the advance.
  Fact 1.12: The Muslims arrived at Jerusalem around early November.
  Fact 1.13: The Byzantine garrison withdrew into the fortified city of Jerusalem.

Retrieved items:
<item 1>
Siege of Germanicia
The Siege of Germanicia or Marash was led by Muslim forces of the Rashidun Caliphate during their campaigns in Anatolia in 638. The city surrendered without
much bloodshed. This expedition is important because it marks the end of the military career of the legendary Arab Muslim general Khalid ibn Walid, who was
dismissed from the army a few months after his return from the expedition.
</item 1>

<item 2>
Siege of Jerusalem (636–637)
In 634, Abu Bakr died and was succeeded by Umar, who continued his own war of conquest. In May 636, Emperor Heraclius launched a major expedition to regain the
lost territory, but his army was defeated decisively at the Battle of Yarmouk in August 636. Thereafter, Abu Ubaidah, the Muslim commander - in - chief of the
Rashidun army in Syria, held a council of war in early October 636 to discuss future plans. Opinions of objectives varied between the coastal city of Caesarea
and Jerusalem. Abu Ubaidah could see the importance of both these cities, which had resisted all Muslim attempts at capture. Unable to decide on the matter, he
wrote to Caliph Umar for instructions. In his reply, the caliph ordered them to capture the latter. Accordingly, Abu Ubaidah marched towards Jerusalem from
Jabiya, with Khalid ibn Walid and his mobile guard leading the advance. The Muslims arrived at Jerusalem around early November, and the Byzantine garrison
withdrew into the fortified city.
</item 2>

<item 3>
Said Ramadan
He was the son-in-law of Hassan al-Banna, the Muslim Brotherhood's founder, and emerged as one of the brotherhood's main leaders in the 1950s. Ramadan was often
accused by the Egyptian government of Gamal Abdul Nasser of being in the CIA's pay; after being expelled from Egypt for his activities, Ramadan moved to Saudi
Arabia where he was one of the original members of the constituent council of the Muslim World League, a charity and missionary group funded by the Saudi
government. From the 1950s, he was considered the Muslim Brotherhood's unofficial "foreign minister." He reestablished branches of the Muslim Brotherhood in
Jordan, Syria, Lebanon and Saudi Arabia between 1956 and 1958.
</item 3>

<item 4>
Rabat
The French invaded Morocco in 1912 and established a protectorate. The French administrator of Morocco, General Hubert Lyautey, decided to relocate the
country's capital from Fez to Rabat. Among other factors, rebellious citizens had made Fez an unstable place. Sultan Moulay Youssef followed the decision of the
French and moved his residence to Rabat. In 1913, Gen. Lyautey hired Henri Prost who designed the Ville Nouvelle (Rabat's modern quarter) as an administrative
sector. When Morocco achieved independence in 1955, Mohammed V, the then King of Morocco, chose to have the capital remain at Rabat.
</item 4>

<item 5>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 5>

<item 6>
Islamia College University
At the foundation stone laying ceremony, Sir Roos Keppel and other British officials were present, so Haji Sahib hid his face in his sheet (Chadar) from them
and was led by Sheikh Muhammad Ibrahim to the place where he was to lay the foundation stone. After laying the stone Haji Sahib went to Tehkal and then returned
to the tribal territory.
</item 6>

<item 7>
Uzbekistan
Following 11 September 2001 terrorist attacks in the U.S., Uzbekistan approved the U.S. Central Command's request for access to an air base, the Karshi-Khanabad
airfield, in southern Uzbekistan. However, Uzbekistan demanded that the U.S. withdraw from the airbases after the Andijan massacre and the U.S. reaction to this
massacre. The last US troops left Uzbekistan in November 2005.
</item 7>

<item 8>
Mawdud
In 1113 Toghtekin of Damascus, tired of the ravages by the Christian forces against his territories, appealed to Mawdud to join him to invade the Kingdom of
Jerusalem. The two pillaged Galilee and besieged Tiberias, though without being able to capture it. On June 28, however, the Muslims defeated King Baldwin I of
Jerusalem's army at the Battle of Al-Sannabra. Reinforcements saved the Christian forces from total annihilation and prevented the Muslim commanders from
exploiting the victory, and ultimately forced them to retreat to Damascus due to a lack of supplies.
</item 8>

<item 9>
Battle of Badr
Battle of Badr Part of the Muslim - Quraish Wars Scene from Siyer - i Nebi, Hamza and Ali leading the Muslim armies at Badr. The writing is Ottoman Naskh. Date
13 March 624 CE / 17 Ramadan, 2 AH Location At the wells of Badr, 70 mi (110 km) southwest of Medina Result Decisive Muslim victory Belligerents Muslims of
Medina Quraish of Mecca Commanders and leaders Muhammad Hamza ibn Abd al - Muttalib Ali ibn Abi Talib Abu - Bakr Umar ibn Al - Khattab Abu Jahl ⱶ Utba ibn
Rabi'ah ⱶ Umayyah ibn Khalaf ⱶ Hind al - Hunnud Strength 313 infantry and cavalry: 2 horses and 70 camels 950 infantry and cavalry: 100 horses and 170 camels
Casualties and losses 14 killed 70 killed, 70 prisoners
</item 9>

<item 10>
Operation Praying Mantis
According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer, ending the eight-year conflict
between the Persian Gulf neighbors.
</item 10>

<item 11>
Umayyad Caliphate
Around 746, Abu Muslim assumed leadership of the Hashimiyya in Khurasan. In 747, he successfully initiated an open revolt against Umayyad rule, which was
carried out under the sign of the black flag. He soon established control of Khurasan, expelling its Umayyad governor, Nasr ibn Sayyar, and dispatched an army
westwards. Kufa fell to the Hashimiyya in 749, the last Umayyad stronghold in Iraq, Wasit, was placed under siege, and in November of the same year Abu al-Abbas
was recognized as the new caliph in the mosque at Kufa.[citation needed] At this point Marwan mobilized his troops from Harran and advanced toward Iraq. In
January 750 the two forces met in the Battle of the Zab, and the Umayyads were defeated. Damascus fell to the Abbasids in April, and in August, Marwan was
killed in Egypt.
</item 11>

<item 12>
Umayyad Caliphate
Following this battle, Ali fought a battle against Muawiyah, known as the Battle of Siffin. The battle was stopped before either side had achieved victory, and
the two parties agreed to arbitrate their dispute. After the battle Amr ibn al-As was appointed by Muawiyah as an arbitrator, and Ali appointed Abu Musa
Ashaari. Seven months later, in February 658, the two arbitrators met at Adhruh, about 10 miles north west of Maan in Jordon. Amr ibn al-As convinced Abu Musa
Ashaari that both Ali and Muawiyah should step down and a new Caliph be elected. Ali and his supporters were stunned by the decision which had lowered the
Caliph to the status of the rebellious Muawiyah I. Ali was therefore outwitted by Muawiyah and Amr. Ali refused to accept the verdict and found himself
technically in breach of his pledge to abide by the arbitration. This put Ali in a weak position even amongst his own supporters.
</item 12>

<item 13>
Umayyad Caliphate
This put Ali in a weak position even amongst his own supporters. The most vociferous opponents in Ali's camp were the very same people who had forced Ali into
the ceasefire. They broke away from Ali's force, rallying under the slogan, "arbitration belongs to God alone." This group came to be known as the Kharijites
("those who leave"). In 659 Ali's forces and the Kharijites met in the Battle of Nahrawan. Although Ali won the battle, the constant conflict had begun to
affect his standing, and in the following years some Syrians seem to have acclaimed Muawiyah as a rival caliph.
</item 13>

<item 14>
Battle of Uhud
The battle was fought on Saturday, 22 December 624 (7 Shawwal AH 3 in the Islamic calendar) at the valley located in front of Mount Uhud. It occurred between a
force from the Muslim community of Medina led by the Islamic prophet Muhammad, and a force led by Abu Sufyan ibn Harb from Mecca, the town from which many of
the Muslims had previously emigrated. The Battle of Uhud was the second military encounter between the Meccans and the Muslims, preceded by the Battle of Badr
in 624, where a small Muslim army had defeated a larger Meccan army.
</item 14>

<item 15>
September 11 attacks
During the planning stage of the attacks, Mohamed Atta, the hijacker and pilot of Flight 11, thought the White House might be too tough a target and sought an
assessment from Hani Hanjour (who hijacked and piloted Flight 77). Atta said al-Qaeda initially planned to target nuclear installations rather than the World
Trade Center and the Pentagon, but decided against it, fearing things could "get out of control". Final decisions on targets, according to Atta, were left in
the hands of the pilots.
</item 15>

<item 16>
Umayyad Caliphate
The Hashimiyya movement (a sub-sect of the Kaysanites Shia), led by the Abbasid family, overthrew the Umayyad caliphate. The Abbasids were members of the Hashim
clan, rivals of the Umayyads, but the word "Hashimiyya" seems to refer specifically to Abu Hashim, a grandson of Ali and son of Muhammad ibn al-Hanafiyya.
According to certain traditions, Abu Hashim died in 717 in Humeima in the house of Muhammad ibn Ali, the head of the Abbasid family, and before dying named
Muhammad ibn Ali as his successor. This tradition allowed the Abbasids to rally the supporters of the failed revolt of Mukhtar, who had represented themselves
as the supporters of Muhammad ibn al-Hanafiyya.
</item 16>

<item 17>
Iran
On November 4, 1979, a group of students seized the United States Embassy and took the embassy with 52 personnel and citizens hostage, after the United States
refused to return Mohammad Reza Pahlavi to Iran to face trial in the court of the new regime. Attempts by the Jimmy Carter administration to negotiate for the
release of the hostages, and a failed rescue attempt, helped force Carter out of office and brought Ronald Reagan to power. On Jimmy Carter's final day in
office, the last hostages were finally set free as a result of the Algiers Accords.
</item 17>

<item 18>
United Nations General Assembly resolution ES-10/L.22
On 6 December 2017, US President Donald Trump said that he would recognise Jerusalem as Israel's capital and begin the process of moving the embassy from Tel
Aviv to Jerusalem. This was a departure from previous Security Council resolutions and prevailing international norms (where no state either recognises
Jerusalem as a national capital nor has an embassy there).
</item 18>

<item 19>
Al-Aqsa Mosque
Islamic tradition holds that Muhammad led prayers towards this site until the seventeenth month after the emigration, when God directed him to turn towards the
Kaaba.
</item 19>

<item 20>
Umayyad Caliphate
The conflict was arduous and bloody, and the Arab army even suffered a major defeat at the Battle of Marj Ardabil in 730. Marwan ibn Muhammad, the future Marwan
II, finally ended the war in 737 with a massive invasion that is reported to have reached as far as the Volga, but the Khazars remained unsubdued.
</item 20>
=== END ITEM id=86074191b4dcab03 ===
