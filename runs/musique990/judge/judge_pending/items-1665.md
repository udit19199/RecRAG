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

=== ITEM id=903932f97cc259b2 ===
Gold sentences and facts:
Sentence 0: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia. The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
  Fact 0.0: Belgrade is also known as Belgrade with Boris Malagurski.
  Fact 0.1: Belgrade is a 2013 Serbian documentary film.
  Fact 0.2: Belgrade was directed by Boris Malagurski.
  Fact 0.3: Belgrade is about Belgrade, the capital of Serbia.
  Fact 0.4: Belgrade had its world premiere on 19 October 2013.
  Fact 0.5: The world premiere of Belgrade was at Sava Centar in Belgrade.
  Fact 0.6: Belgrade was aired on Radio Television Serbia on 20 October 2014.
Sentence 1: Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations (Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
  Fact 1.0: The Federal Republic of Yugoslavia was formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia.
  Fact 1.1: The Federal Republic of Yugoslavia existed from 1992 to 2002.
  Fact 1.2: Due to a UN ban, the Federal Republic of Yugoslavia was allowed to compete as Independent Olympic Participants at the 1992 Summer Olympics.
  Fact 1.3: The Federal Republic of Yugoslavia was not allowed to compete at the 1994 Winter Olympics.
  Fact 1.4: Croatia and Slovenia began to compete as independent teams at the Olympics starting at the 1992 Winter Games.
  Fact 1.5: Bosnia and Herzegovina began to compete as an independent team at the 1992 Summer Games.
  Fact 1.6: As of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently.
  Fact 1.7: Kosovo, a former autonomous province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
Sentence 2: Dr. Petar Trifunović (31 August 1910, Dubrovnik – 8 December 1980, Belgrade) was an International Grandmaster and five-times Yugoslav Champion of chess.
  Fact 2.0: Petar Trifunović was born on 31 August 1910 in Dubrovnik.
  Fact 2.1: Petar Trifunović died on 8 December 1980 in Belgrade.
  Fact 2.2: Petar Trifunović was an International Grandmaster of chess.
  Fact 2.3: Petar Trifunović was five-times Yugoslav Champion of chess.
Sentence 3: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 3.0: Serbian is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 3.1: Serbian is the official language of Serbia.
  Fact 3.2: Serbian is co-official in the territory of Kosovo.
  Fact 3.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 3.4: Serbian is a recognized minority language in Montenegro.
  Fact 3.5: In Montenegro, Serbian is spoken by the relative majority of the population.
  Fact 3.6: Serbian is a recognized minority language in Croatia.
  Fact 3.7: Serbian is a recognized minority language in North Macedonia.
  Fact 3.8: Serbian is a recognized minority language in Romania.
  Fact 3.9: Serbian is a recognized minority language in Hungary.
  Fact 3.10: Serbian is a recognized minority language in Slovakia.
  Fact 3.11: Serbian is a recognized minority language in the Czech Republic.

Retrieved items:
<item 1>
And Love Has Vanished
And Love Has Vanished () is a 1961 Yugoslavian drama film directed by Aleksandar Petrović. It was entered into the 1962 Cannes Film Festival.
</item 1>

<item 2>
Aleksandar Petrović (film director)
Aleksandar "Saša" Petrović (14 January 1929 – 20 August 1994) was a French-born acclaimed Serbian and Yugoslav film director who was one of the leading European
directors in the 1960s and one of the major figures of the Yugoslav Black Wave. Two of his films were nominated for the Academy Award for Best Foreign Language
Film: "Three" in 1966 and "I Even Met Happy Gypsies" ("Feather Gatherers") in 1967. The latter (original title "Skupljaci perja") was the first movie that
presented the existence of Gypsies in society and everyday life; it was also the first full-feature film where Gypsies spoke their own language, Roma. Most
roles were interpreted by real Gypsies; this was their movie. "As a child, I observed them and saw in these people faith and irrationality," said Petrović "I
Even Met Happy Gypsies" won the FIPRESCI Prize and the Grand Prize of the Jury at the Cannes Film Festival; it also received a nomination for a Golden Globe.
</item 2>

<item 3>
Kazakhstan at the Olympics
Kazakhstan first participated at the Olympic Games as an independent nation in 1994, and has sent athletes to compete in every Games since then. Prior to the
dissolution of the Soviet Union, Kazakh athletes competed as part of the Soviet Union at the Olympics, and were also part of the Unified Team in 1992.
</item 3>

<item 4>
Slavs
The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003),
later Serbia and Montenegro (2003–2006).
</item 4>

<item 5>
Josip Broz Tito
Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 –
the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern
Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a
massive celebration.
</item 5>

<item 6>
Yugoslavia at the Olympics
Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to
compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations
(Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer
Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous
province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
</item 6>

<item 7>
Zimbabwe at the Olympics
Zimbabwe participated for the first time at the Olympic Games under its current name in 1980, and has sent athletes to compete in every Summer Olympic Games
since then. Previously, it competed at the Games under the name Rhodesia in 1928, 1960 and 1964. The 2014 Winter Olympics in Sochi marked Zimbabwe's first
participation at the Winter Olympic Games, with Oskar Hauser, the Austrian born Zimbabwean, participating in the biathlon.
</item 7>

<item 8>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 8>

<item 9>
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 9>

<item 10>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 10>

<item 11>
The White Suit
The White Suit () is a 1999 Serbian language film directed by Lazar Ristovski. It was a co-production between the United Kingdom and Federal Republic of
Yugoslavia. It was Yugoslavia's official Best Foreign Language Film submission at the 72nd Academy Awards, but did not manage to receive a nomination.
</item 11>

<item 12>
Aleksandar Petrović (film director)
In 1967 Petrović was a member of the jury at the 17th Berlin International Film Festival.
</item 12>

<item 13>
2004 Summer Olympics
The Games saw 10,625 athletes compete, some 600 more than expected, accompanied by 5,501 team officials from 201 countries. There were 301 medal events in 28
different sports. Athens 2004 marked the first time since the 1996 Summer Olympics that all countries with a National Olympic Committee were in attendance. 2004
also marked the return of the Olympic Games to the city where they began. Having previously hosted the Olympics in 1896, Athens became one of only four cities
to have hosted the Summer Olympic Games on two separate occasions at the time (together with Paris, London and Los Angeles
</item 13>

<item 14>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 14>

<item 15>
Albania at the Olympics
Albania first participated at the Summer Olympic Games in 1972. They missed the next four games, two of them due to the 1980 and 1984 boycotts, but returned for
the 1992 games in Barcelona. They have appeared in all games since then. They made their Winter Olympic Games debut in 2006. Albania normally competes in events
that include swimming, athletics, weightlifting, shooting and wrestling. The country has not yet won an Olympic medal, and along with Bosnia and Herzegovina, it
is the only European non-microstate without an Olympic medal. They have been represented by the Albanian National Olympic Committee since 1972.
</item 15>

<item 16>
Olympic Games ceremony
Each country's delegation is led by a sign with the name of their country and by their nation's flag. Traditionally, Greece always enters first and leads the
parade because of its historical status as the progenitor of the Olympics, and the host nation enters last. All other participating teams enter after Greece and
before the host nation, in order according to a language selected by the organizing committee for those games, which is usually the dominant language in the
area of the host city. Announcers announce each country's name in English, French and the dominant language of the area of the host city, if neither English nor
French is the dominant language.
</item 16>

<item 17>
Estonia
Sport plays an important role in Estonian culture. After declaring independence from Russia in 1918, Estonia first competed as a nation at the 1920 Summer
Olympics, although the National Olympic Committee was established in 1923. Estonian athletes took part of the Olympic Games until the country was annexed by the
Soviet Union in 1940. The 1980 Summer Olympics Sailing regatta was held in the capital city Tallinn. After regaining independence in 1991, Estonia has
participated in all Olympics. Estonia has won most of its medals in athletics, weightlifting, wrestling and cross-country skiing. Estonia has had very good
success at the Olympic games given the country's small population. Estonia's best results were being ranked 13th in the medal table at the 1936 Summer Olympics,
and 12th at the 2006 Winter Olympics.
</item 17>

<item 18>
Moldova at the 1996 Summer Olympics
Moldova competed in the Summer Olympic Games as an independent nation for the first time at the 1996 Summer Olympics in Atlanta, United States. Previously,
Moldovan athletes competed for the Unified Team at the 1992 Winter Olympics.
</item 18>

<item 19>
Petar Trifunović
Dr. Petar Trifunović (31 August 1910, Dubrovnik – 8 December 1980, Belgrade) was an International Grandmaster and five-times Yugoslav Champion of chess.
</item 19>

<item 20>
Marko Jevtović
Marko Jevtović (, born 5 January 1987 in Belgrade, SR Serbia, Yugoslavia) is a Serbian table tennis player. At the 2009 Summer Universiade, he won a bronze
medal in the Men's doubles. He competed at the 2012 Summer Olympics in the Men's singles, but was defeated in the first round.
</item 20>
=== END ITEM id=903932f97cc259b2 ===

=== ITEM id=29d7a3b61f4dda18 ===
Gold sentences and facts:
Sentence 0: Lawrence Hilton - Jacobs - Joseph Jackson Angela Bassett - Katherine Jackson Holly Robinson Peete - Diana Ross Margaret Avery - Martha Scruse Billy Dee Williams - Berry Gordy Vanessa Williams - Suzanne de Passe Wylie Draper - Michael Jackson Abolade David Olatunde - Michael Jackson (baby) Alex Burrall - Michael Jackson (ages 6 -- 8) Jason Weaver - Michael Jackson (ages 9 -- 14) Colin Steele - Jermaine Jackson Jermaine Jackson II - Jermaine Jackson (ages 10 -- 17) Terrence Howard - Jackie Jackson Bumper Robinson - Jackie Jackson (ages 12 -- 16) Monica Calhoun - Rebbie Jackson Ebonie Smith - La Toya Jackson Kelli Martin - La Toya Jackson (ages 8 -- 10) Angel Vargas - Tito Jackson Shakiem Jamar Evans - Tito Jackson (ages 11 -- 15) Maya Nicole Johnson - Janet Jackson Monica Allison - Hazel Gordy Robert Redcross - Randy Jackson Nicolas Phillips - Randy Jackson (age 7 - 9) Marcus Maurice - Marlon Jackson Floyd Myers, Jr. - Marlon Jackson (age 7 - 9) Jacen Wilkerson - Marlon Jackson (ages 10 -- 15)
  Fact 0.0: Lawrence Hilton-Jacobs played Joseph Jackson.
  Fact 0.1: Angela Bassett played Katherine Jackson.
  Fact 0.2: Holly Robinson Peete played Diana Ross.
  Fact 0.3: Margaret Avery played Martha Scruse.
  Fact 0.4: Billy Dee Williams played Berry Gordy.
  Fact 0.5: Vanessa Williams played Suzanne de Passe.
  Fact 0.6: Wylie Draper played Michael Jackson.
  Fact 0.7: Abolade David Olatunde played Michael Jackson (baby).
  Fact 0.8: Alex Burrall played Michael Jackson (ages 6-8).
  Fact 0.9: Jason Weaver played Michael Jackson (ages 9-14).
  Fact 0.10: Colin Steele played Jermaine Jackson.
  Fact 0.11: Jermaine Jackson II played Jermaine Jackson (ages 10-17).
  Fact 0.12: Terrence Howard played Jackie Jackson.
  Fact 0.13: Bumper Robinson played Jackie Jackson (ages 12-16).
  Fact 0.14: Monica Calhoun played Rebbie Jackson.
  Fact 0.15: Ebonie Smith played La Toya Jackson.
  Fact 0.16: Kelli Martin played La Toya Jackson (ages 8-10).
  Fact 0.17: Angel Vargas played Tito Jackson.
  Fact 0.18: Shakiem Jamar Evans played Tito Jackson (ages 11-15).
  Fact 0.19: Maya Nicole Johnson played Janet Jackson.
  Fact 0.20: Monica Allison played Hazel Gordy.
  Fact 0.21: Robert Redcross played Randy Jackson.
  Fact 0.22: Nicolas Phillips played Randy Jackson (age 7-9).
  Fact 0.23: Marcus Maurice played Marlon Jackson.
  Fact 0.24: Floyd Myers, Jr. played Marlon Jackson (age 7-9).
  Fact 0.25: Jacen Wilkerson played Marlon Jackson (ages 10-15).
Sentence 1: Anthology is a compilation of Motown hits by pop and R&B singer Michael Jackson with additional hits by The Jackson 5 and rare, unreleased material from 1973. The album was originally released in the U.S. on November 14, 1986 and re-released on November 8, 1995 and has sold three million copies worldwide.
  Fact 1.0: Anthology is a compilation of Motown hits by pop and R&B singer Michael Jackson.
  Fact 1.1: Anthology includes additional hits by The Jackson 5.
  Fact 1.2: Anthology includes rare, unreleased material from 1973.
  Fact 1.3: Anthology was originally released in the U.S. on November 14, 1986.
  Fact 1.4: Anthology was re-released on November 8, 1995.
  Fact 1.5: Anthology has sold three million copies worldwide.
Sentence 2: ``Is She Really Going Out with Him? ''is the first single released by British musician Joe Jackson in September 1978. The track, which was to achieve greater commercial success when reissued in 1979, was included on Jackson's debut album, Look Sharp!.
  Fact 2.0: 'Is She Really Going Out with Him?' is the first single released by British musician Joe Jackson in September 1978.
  Fact 2.1: The track 'Is She Really Going Out with Him?' was to achieve greater commercial success when reissued in 1979.
  Fact 2.2: The track 'Is She Really Going Out with Him?' was included on Jackson's debut album, Look Sharp!

Retrieved items:
<item 1>
The Broadway Album
The Broadway Album is the twenty-fourth studio album by director, composer, actress and singer Barbra Streisand, released by Columbia Records on November 5,
1985. Consisting mainly of classic show tunes, the album marked a major shift in Streisand's career. She had spent ten years appearing in musicals and singing
standards on her albums in the 1960s. Beginning with the album "Stoney End" in 1971 and ending with the album "Emotion" in 1984, Streisand sang mostly rock,
pop, folk, and disco-oriented songs for Columbia records. Noted Broadway composer Stephen Sondheim personally penned additional lyrics for the songs "Putting It
Together" and "Send in the Clowns" on request of the singer. The album, originally released on the Columbia label and subsequently re-released by Columbia and
Sony Records, was a critical and commercial success. First certified gold by the RIAA on January 13, 1986, it reached four times platinum on January 31, 1995.
</item 1>

<item 2>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 2>

<item 3>
If You See Him/If You See Her
``If You See Him / If You See Her ''is a song written by Terry McBride, Jennifer Kimball and Tommy Lee James, and recorded by American country music artist Reba
McEntire, along with the duo Brooks & Dunn. It served as the title track to each artist's respective 1998 albums (If You See Him for Reba, and If You See Her
for Brooks & Dunn), both released on June 2 of that year. The song was concurrently promoted and distributed by both artists' labels: MCA Nashville and Arista
Nashville, then the respective labels for McEntire and Brooks & Dunn. It is the only single to feature both Kix Brooks & Ronnie Dunn on vocals.
</item 3>

<item 4>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 4>

<item 5>
You're Still the One
It depicts Twain on a beach at night and features model John Devoe, who later appeared in her video for ``That Do n't Impress Me Much ''. The video received
heavy rotation, it was Twain's first video to be played on non-country - specific stations such as MTV, VH1, and MuchMusic. The video won awards at the
Billboard Music Video Awards, VH1 Viewer's Choice Awards, and was nominated for an MTV Video Music Award. Two versions of the video were made, one with the
'Original Album Version', released to country channels, and the 'International Version' released to pop and international stations. The 'International Version'
of the video is available on Twain's DVD The Platinum Collection.
</item 5>

<item 6>
The Joey Heatherton Album
The Joey Heatherton Album is a 1972 album by Joey Heatherton. Her cover of the 1957 Ferlin Husky song "Gone" became a minor hit, but the album didn't do
particularly well. Tony Scotti and Tommy Oliver produced and arranged it. It was mixed by Michael Lloyd.
</item 6>

<item 7>
Is She Really Going Out with Him?
``Is She Really Going Out with Him? ''is the first single released by British musician Joe Jackson in September 1978. The track, which was to achieve greater
commercial success when reissued in 1979, was included on Jackson's debut album, Look Sharp!.
</item 7>

<item 8>
She's a Woman
``She's a Woman ''has been described as an example of the rock and roll and rhythm and blues genres. The song, penned mainly by Paul McCartney (Lennon helped
with the lyric and bridge) was his attempt at imitating the vocal style of Little Richard. This is why the song is in such a high register, even for McCartney's
tenor range. Some takes of the song (especially recordings of live concerts) feature an extended outro.
</item 8>

<item 9>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 9>

<item 10>
She Did It
"She Did It" is a song written and originally recorded by Eric Carmen in 1977. Carmen's single was a Top 40 hit on the "Billboard" Hot 100 chart, reaching
number 23. "She Did It" was covered in 1981 by actor and singer Michael Damian, who reached number 69 on the Hot 100 with his version.
</item 10>
=== END ITEM id=29d7a3b61f4dda18 ===

=== ITEM id=4ceb97ea632119b1 ===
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
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 1>

<item 2>
Middle Ages
Depopulation, deurbanisation, invasion, and movement of peoples, which had begun in Late Antiquity, continued in the Early Middle Ages. The barbarian invaders,
including various Germanic peoples, formed new kingdoms in what remained of the Western Roman Empire. In the 7th century, North Africa and the Middle East—once
part of the Eastern Roman Empire—came under the rule of the Caliphate, an Islamic empire, after conquest by Muhammad's successors. Although there were
substantial changes in society and political structures, the break with Antiquity was not complete. The still-sizeable Byzantine Empire survived in the east and
remained a major power. The empire's law code, the Code of Justinian, was rediscovered in Northern Italy in 1070 and became widely admired later in the Middle
Ages. In the West, most kingdoms incorporated the few extant Roman institutions. Monasteries were founded as campaigns to Christianise pagan Europe continued.
The Franks, under the Carolingian dynasty, briefly established the Carolingian Empire during the later 8th and early 9th century.
</item 2>

<item 3>
Hellenistic period
During the Hellenistic period the importance of Greece proper within the Greek-speaking world declined sharply. The great centers of Hellenistic culture were
Alexandria and Antioch, capitals of Ptolemaic Egypt and Seleucid Syria respectively. The conquests of Alexander greatly widened the horizons of the Greek world,
making the endless conflicts between the cities which had marked the 5th and 4th centuries BC seem petty and unimportant. It led to a steady emigration,
particularly of the young and ambitious, to the new Greek empires in the east. Many Greeks migrated to Alexandria, Antioch and the many other new Hellenistic
cities founded in Alexander's wake, as far away as modern Afghanistan and Pakistan.
</item 3>

<item 4>
Ottoman Empire
The economic structure of the Empire was defined by its geopolitical structure. The Ottoman Empire stood between the West and the East, thus blocking the land
route eastward and forcing Spanish and Portuguese navigators to set sail in search of a new route to the Orient. The Empire controlled the spice route that
Marco Polo once used. When Vasco da Gama bypassed Ottoman controlled routes and established direct trade links with India in 1498, and Christopher Columbus
first journeyed to the Bahamas in 1492, the Ottoman Empire was at its zenith.
</item 4>

<item 5>
Normans
Norman cultural and military influence spread from these new European centres to the Crusader states of the Near East, where their prince Bohemond I founded the
Principality of Antioch in the Levant, to Scotland and Wales in Great Britain, to Ireland, and to the coasts of north Africa and the Canary Islands.
</item 5>

<item 6>
Deuteronilus Mensae
Deuteronilus Mensae is a region on Mars 937 km across and centered at . It covers 344°–325° West and 40°–48° North. Deuteronilus region lies just to the north
of Arabia Terra and is included in the Ismenius Lacus quadrangle. It is along the dichotomy boundary, that is between the old, heavily cratered southern
highlands and the low plains of the northern hemisphere. The region contains flat-topped knobby terrain that may have been formed by glaciers at some time in
the past. Deuteronilus Mensae is to the immediate west of Protonilus Mensae and Ismeniae Fossae. Glaciers persist in the region in modern times, with at least
one glacier estimated to have formed as recently as 100,000 to 10,000 years ago. Recent evidence from the radar on the Mars Reconnaissance Orbiter has shown
that parts of Deuteronilus Mensae do indeed contain ice.
</item 6>

<item 7>
Middle Ages
At the emperor's death, the Byzantines had control of most of Italy, North Africa, and a small foothold in southern Spain. Justinian's reconquests have been
criticised by historians for overextending his realm and setting the stage for the Muslim conquests, but many of the difficulties faced by Justinian's
successors were due not just to over-taxation to pay for his wars but to the essentially civilian nature of the empire, which made raising troops difficult.
</item 7>

<item 8>
Umayyad Caliphate
From the caliphate's north-western African bases, a series of raids on coastal areas of the Visigothic Kingdom paved the way to the permanent occupation of most
of Iberia by the Umayyads (starting in 711), and on into south-eastern Gaul (last stronghold at Narbonne in 759). Hisham's reign witnessed the end of expansion
in the west, following the defeat of the Arab army by the Franks at the Battle of Tours in 732. In 739 a major Berber Revolt broke out in North Africa, which
was subdued only with difficulty, but it was followed by the collapse of Umayyad authority in al-Andalus. In India the Arab armies were defeated by the south
Indian Chalukya dynasty and by the north Indian Pratiharas Dynasty in the 8th century and the Arabs were driven out of India. In the Caucasus, the confrontation
with the Khazars peaked under Hisham: the Arabs established Derbent as a major military base and launched several invasions of the northern Caucasus, but failed
to subdue the nomadic Khazars.
</item 8>

<item 9>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 9>

<item 10>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 10>

<item 11>
Oxyrhynchus
For more than 1000 years, the inhabitants of Bahnasa dumped garbage at a series of sites out in the desert sands beyond the town limits. The fact that the town
was built on a canal rather than on the Nile itself was important, because this meant that the area did not flood every year with the rising of the river, as
did the districts along the riverbank. When the canals dried up, the water table fell and never rose again. The area west of the Nile has virtually no rain, so
the garbage dumps of Oxyrhynchus were gradually covered with sand and were forgotten for another 1000 years.
</item 11>

<item 12>
Near East
Parallel with the growth of specialized agencies for conducting or supporting statescraft in the second half of the 20th century has been the collection of
resources for scholarship and research typically in university settings. Most universities teaching the liberal arts have library and museum collections. These
are not new; however, the erection of these into "centres" of national and international interest in the second half of the 20th century have created larger
databases not available to the scholars of the past. Many of these focus on the Ancient Near East or Near East in the sense of Ancient Near East.
</item 12>

<item 13>
History of Europe
The Late Middle Ages spanned the 14th and early 15th centuries. Around 1300, centuries of European prosperity and growth came to a halt. A series of famines and
plagues, such as the Great Famine of 1315–1317 and the Black Death, killed people in a matter of days, reducing the population of some areas by half as many
survivors fled. Kishlansky reports:
</item 13>

<item 14>
Shiraz
Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of
Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from
Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed
through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing
trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus
fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has
a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
</item 14>

<item 15>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 15>

<item 16>
Palermo
As the Roman Empire was falling apart, Palermo fell under the control of several Germanic tribes. The first were the Vandals in 440 AD under the rule of their
king Geiseric. The Vandals had occupied all the Roman provinces in North Africa by 455 establishing themselves as a significant force. They acquired Corsica,
Sardinia and Sicily shortly afterwards. However, they soon lost these newly acquired possessions to the Ostrogoths. The Ostrogothic conquest under Theodoric the
Great began in 488; Theodoric supported Roman culture and government unlike the Germanic Goths. The Gothic War took place between the Ostrogoths and the Eastern
Roman Empire, also known as the Byzantine Empire. Sicily was the first part of Italy to be taken under control of General Belisarius who was commissioned by
Eastern Emperor. Justinian I solidified his rule in the following years.
</item 16>

<item 17>
Middle Ages
As Western Europe witnessed the formation of new kingdoms, the Eastern Roman Empire remained intact and experienced an economic revival that lasted into the
early 7th century. There were fewer invasions of the eastern section of the empire; most occurred in the Balkans. Peace with Persia, the traditional enemy of
Rome, lasted throughout most of the 5th century. The Eastern Empire was marked by closer relations between the political state and Christian Church, with
doctrinal matters assuming an importance in eastern politics that they did not have in Western Europe. Legal developments included the codification of Roman
law; the first effort—the Theodosian Code—was completed in 438. Under Emperor Justinian (r. 527–565), another compilation took place—the Corpus Juris Civilis.
Justinian also oversaw the construction of the Hagia Sophia in Constantinople and the reconquest of North Africa from the Vandals and Italy from the Ostrogoths,
under Belisarius (d. 565). The conquest of Italy was not complete, as a deadly outbreak of plague in 542 led to the rest of Justinian's reign concentrating on
defensive measures rather than further conquests.
</item 17>

<item 18>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 18>

<item 19>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 19>

<item 20>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 20>
=== END ITEM id=4ceb97ea632119b1 ===

=== ITEM id=0c9ae2eccd7b2a60 ===
Gold sentences and facts:
Sentence 0: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 0.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions.
  Fact 0.1: The four former regions were Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 0.2: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 0.3: Ibn Saud united the four regions into a single state.
  Fact 0.4: Ibn Saud united the regions through a series of conquests beginning in 1902.
  Fact 0.5: The conquests began in 1902 with the capture of Riyadh.
  Fact 0.6: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 0.7: Saudi Arabia has since been an absolute monarchy.
  Fact 0.8: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 0.9: The ultraconservative Wahhabi religious movement within Sunni Islam has been called "the predominant feature of Saudi culture".
  Fact 0.10: The global spread of the Wahhabi movement is largely financed by the oil and gas trade.
  Fact 0.11: Saudi Arabia is sometimes called "the Land of the Two Holy Mosques".
  Fact 0.12: That name refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 0.13: Mecca and Medina are the two holiest places in Islam.
  Fact 0.14: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 0.15: As of 2013, 20 million people in Saudi Arabia were Saudi nationals.
  Fact 0.16: As of 2013, 8 million people in Saudi Arabia were foreigners.
  Fact 0.17: As of 2017, the population of Saudi Arabia is 33 million.
  Fact 0.18: The state's official language is Arabic.
Sentence 1: According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer, ending the eight-year conflict between the Persian Gulf neighbors.
  Fact 1.0: According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer.
  Fact 1.1: The ceasefire ended the eight-year conflict between the Persian Gulf neighbors.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea, north of Yemen.
  Fact 2.3: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 2.4: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 2.5: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 2.6: The exact size of Saudi Arabia remains unknown because of the undefined boundaries.
  Fact 2.7: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.8: The Saudi government estimate of the country's area is 2,217,949 square kilometres.
  Fact 2.9: Other reputable estimates of the country's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 2.10: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 2.11: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
  Fact 3.0: The term "Near East" has been disgraced in diplomatic and military circles.
  Fact 3.1: "Middle East" prevailed over "Near East" in diplomatic and military circles.
  Fact 3.2: "Near East" continues in some circles at the discretion of the defining agency or academic department.
  Fact 3.3: The Near East and Middle East are not generally considered distinct regions as they were at their original definition.

Retrieved items:
<item 1>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 1>

<item 2>
Near East
Parallel with the growth of specialized agencies for conducting or supporting statescraft in the second half of the 20th century has been the collection of
resources for scholarship and research typically in university settings. Most universities teaching the liberal arts have library and museum collections. These
are not new; however, the erection of these into "centres" of national and international interest in the second half of the 20th century have created larger
databases not available to the scholars of the past. Many of these focus on the Ancient Near East or Near East in the sense of Ancient Near East.
</item 2>

<item 3>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 3>

<item 4>
Gamal Abdel Nasser
Simultaneous with Israel's February raid, the Baghdad Pact was formed between some regional allies of the UK. Nasser considered the Baghdad Pact a threat to his
efforts to eliminate British military influence in the Middle East, and a mechanism to undermine the Arab League and "perpetuate [Arab] subservience to Zionism
and [Western] imperialism". Nasser felt that if he was to maintain Egypt's regional leadership position he needed to acquire modern weaponry to arm his
military. When it became apparent to him that Western countries would not supply Egypt under acceptable financial and military terms, Nasser turned to the
Eastern Bloc and concluded a US$320,000,000 armaments agreement with Czechoslovakia on 27 September. Through the Czechoslovakian arms deal, the balance of power
between Egypt and Israel was more or less equalized and Nasser's role as the Arab leader defying the West was enhanced.
</item 4>

<item 5>
Wilkes Land
Wilkes Land is a large district of land in eastern Antarctica, formally claimed by Australia as part of the Australian Antarctic Territory, though the validity
of this claim has been placed for the period of the operation of the Antarctic Treaty, to which Australia is a signatory. It fronts on the southern Indian Ocean
between Queen Mary Coast and Adelie Land, extending from Cape Hordern in 100°31' E to Pourquoi Pas Point, in 136°11' E. The region extends as a sector about
2600 km towards the South Pole, with an estimated land area of 2,600,000 km², mostly glaciated. It is further subdivided in the following coastal areas which
can also be thought of as sectors extending to the South Pole:
</item 5>

<item 6>
Near East
The U.S. Agency for International Development (USAID), an independent agency under the Department of State established in place of the Marshall Plan for the
purpose of determining and distributing foreign aid, does not use the term Near East. Its definition of Middle East corresponds to that of the State Department,
which officially prefers the term Near East.
</item 6>

<item 7>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 7>

<item 8>
Pennell Coast
Pennell Coast is that portion of the coast of Antarctica between Cape Williams and Cape Adare. To the west of Cape Williams lies Oates Coast, and to the east
and south of Cape Adare lies Borchgrevink Coast. Named by New Zealand Antarctic Place-Names Committee (NZ-APC) in 1961 after Lieutenant Harry Pennell, Royal
Navy, commander of the Terra Nova, the expedition ship of the British Antarctic Expedition, 1910-13. Pennell engaged in oceanographic work in the Ross Sea
during this period. In February 1911 he sailed along this coast in exploration and an endeavor to land the Northern Party led by Lieutenant Victor Campbell.
</item 8>

<item 9>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 9>

<item 10>
Dwight D. Eisenhower
In November 1942, he was also appointed Supreme Commander Allied Expeditionary Force of the North African Theater of Operations (NATOUSA) through the new
operational Headquarters Allied (Expeditionary) Force Headquarters (A(E)FHQ). The word "expeditionary" was dropped soon after his appointment for security
reasons. The campaign in North Africa was designated Operation Torch and was planned underground within the Rock of Gibraltar. Eisenhower was the first
non-British person to command Gibraltar in 200 years.
</item 10>
=== END ITEM id=0c9ae2eccd7b2a60 ===

=== ITEM id=df324f8d8dad35f3 ===
Gold sentences and facts:
Sentence 0: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong Khaem District of Bangkok.
  Fact 0.0: Bang Bon is one of the 50 districts (khet) of Bangkok, Thailand.
Sentence 1: Siddhi Savetsila was born in Bangkok. He comes from an aristocratic background. His father was a high-ranking official in the royal government. His paternal grandfather was Henry Alabaster who was the British consul in Siam during the reign of King Rama IV (Mongkut) and then served as an advisor to King Rama V (Chulalongkorn). His mother was an offspring of the influential Bunnag family, the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut), making him a direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
  Fact 1.0: Siddhi Savetsila was born in Bangkok.
  Fact 1.1: Siddhi Savetsila comes from an aristocratic background.
  Fact 1.2: The father of Siddhi Savetsila was a high-ranking official in the royal government.
  Fact 1.3: The paternal grandfather of Siddhi Savetsila was Henry Alabaster.
  Fact 1.4: Henry Alabaster was the British consul in Siam during the reign of King Rama IV (Mongkut).
  Fact 1.5: Henry Alabaster then served as an advisor to King Rama V (Chulalongkorn).
  Fact 1.6: The mother of Siddhi Savetsila was an offspring of the influential Bunnag family.
  Fact 1.7: The mother of Siddhi Savetsila was the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut).
  Fact 1.8: Siddhi Savetsila is a direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
Sentence 2: The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island Koh Phi Phi.
  Fact 2.0: The Beach is a 2000 English-language drama film.
  Fact 2.1: The Beach was directed by Danny Boyle.
  Fact 2.2: The Beach is based on the 1996 novel of the same name by Alex Garland.
  Fact 2.3: The Beach was adapted for the film by John Hodge.
  Fact 2.4: The Beach stars Leonardo DiCaprio.
  Fact 2.5: The Beach stars Tilda Swinton.
  Fact 2.6: The Beach stars Virginie Ledoyen.
  Fact 2.7: The Beach stars Guillaume Canet.
  Fact 2.8: The Beach stars Robert Carlyle.
  Fact 2.9: The Beach was filmed on the Thai island Koh Phi Phi.

Retrieved items:
<item 1>
The Beach (film)
Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh to make it
more ``paradise - like ''. The production altered some sand dunes and cleared some coconut trees and grass to widen the beach. Fox set aside a fund to
reconstruct and return the beach to its natural state; however, lawsuits were filed by environmentalists who believed the damage to the ecosystem was permanent
and restoration attempts had failed. Following shooting of the film, there was a clear flat area at one end of the beach that was created artificially with an
odd layout of trees which was never rectified, and the entire area remained damaged from the original state until the tsunami of 2004.
</item 1>

<item 2>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 2>

<item 3>
Stinson Beach, California
Stinson Beach is a census-designated place in Marin County, California, on the west coast of the United States. Stinson Beach is located east-southeast of
Bolinas, at an elevation of 26 feet (8 m). The population of the Stinson Beach CDP (census-designated place) was 632 at the 2010 census.
</item 3>

<item 4>
Dillon Beach, California
Dillon Beach is a census-designated place (CDP) in Marin County, California, United States. Dillon Beach is located west of Tomales, at an elevation of 89 feet
(27 m). The population was 283 at the 2010 census. Dillon Beach was named after the founder, George Dillon, who settled there in 1858. The area includes a
public access beach, as well as a private beach resort, the only private beach in California.
</item 4>

<item 5>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 5>

<item 6>
Sundance Beach
Sundance Beach is a summer village in Alberta, Canada. It is located on the northern shore of Pigeon Lake. Mission Beach is a locality within the summer
village.
</item 6>

<item 7>
Beach City, Ohio
Beach City is a village in Stark County, Ohio, United States. The population was 1,033 at the 2010 census. It is part of the Canton-Massillon, OH Metropolitan
Statistical Area.
</item 7>

<item 8>
The Beach (film)
The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for
the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island
Koh Phi Phi.
</item 8>

<item 9>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 9>

<item 10>
Siddhi Savetsila
Siddhi Savetsila was born in Bangkok. He comes from an aristocratic background. His father was a high-ranking official in the royal government. His paternal
grandfather was Henry Alabaster who was the British consul in Siam during the reign of King Rama IV (Mongkut) and then served as an advisor to King Rama V
(Chulalongkorn). His mother was an offspring of the influential Bunnag family, the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut), making him a
direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
</item 10>
=== END ITEM id=df324f8d8dad35f3 ===

=== ITEM id=1c7214ad0fd5120a ===
Gold sentences and facts:
Sentence 0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 0.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 0.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 0.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean.
  Fact 0.3: The Ottoman-Portuguese naval wars in the Indian Ocean occurred throughout the 16th century.
  Fact 0.4: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 0.5: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean.
  Fact 0.6: The Ajuran Empire defied the Portuguese monopoly by employing a new coinage which followed the Ottoman pattern.
  Fact 0.7: The new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 1: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 1.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 1.1: The dynasty defeated Siam in 1614.
  Fact 1.2: The dynasty restored a smaller, more manageable kingdom.
  Fact 1.3: The restored kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 1.4: The Restored Toungoo kings created a legal and political framework.
  Fact 1.5: The basic features of the Restored Toungoo kings' framework would continue well into the 19th century.
  Fact 1.6: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 1.7: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 1.8: The kingdom's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 1.9: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 1.10: From the 1720s onward, the kingdom was beset with a nagging rebellion in Lan Na.
  Fact 1.11: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 1.12: Hanthawaddy forces sacked Ava in 1752.
  Fact 1.13: The sacking of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 2: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 2.0: Myanmar, also known as Burma, is the northwestern-most country of mainland Southeast Asia.
  Fact 2.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 2.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 2.3: Myanmar lies to the southeast of the Himalayas.
  Fact 2.4: Myanmar has the Bay of Bengal to its west.
  Fact 2.5: Myanmar has the Andaman Sea to its south.
  Fact 2.6: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 3: Viengthong is a district ("muang") of Houaphanh Province in northeastern Laos. It is the gateway to the Nam Et-Phou Louey National Protected Area (NPA), which is home to a number of endangered species including tigers. The park headquarters are in the town.
  Fact 3.0: Viengthong is a district ('muang') of Houaphanh Province in northeastern Laos.
  Fact 3.1: Viengthong is the gateway to the Nam Et-Phou Louey National Protected Area (NPA).
  Fact 3.2: The Nam Et-Phou Louey NPA is home to a number of endangered species, including tigers.
  Fact 3.3: The park headquarters are in the town.

Retrieved items:
<item 1>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 1>

<item 2>
Mali
In the late 14th century, the Songhai gradually gained independence from the Mali Empire and expanded, ultimately subsuming the entire eastern portion of the
Mali Empire. The Songhai Empire's eventual collapse was largely the result of a Moroccan invasion in 1591, under the command of Judar Pasha. The fall of the
Songhai Empire marked the end of the region's role as a trading crossroads. Following the establishment of sea routes by the European powers, the trans-Saharan
trade routes lost significance.
</item 2>

<item 3>
Somalis
Somali dialects are divided into three main groups: Northern, Benaadir and Maay. Northern Somali (or Northern-Central Somali) forms the basis for Standard
Somali. Benaadir (also known as Coastal Somali) is spoken on the Benadir coast from Adale to south of Merca, including Mogadishu, as well as in the immediate
hinterland. The coastal dialects have additional phonemes which do not exist in Standard Somali. Maay is principally spoken by the Digil and Mirifle (Rahanweyn)
clans in the southern areas of Somalia.
</item 3>

<item 4>
Yaruba dynasty
The Yaruba dynasty () (also spelled Ya'Aruba or Ya'arubi) were rulers of Oman between 1624 and 1742, holding the title of Imam. They expelled the Portuguese
from coastal strongholds in Muscat and united the country. They improved agriculture, expanded trade and built up Oman into a major maritime power. Their forces
expelled the Portuguese from East Africa north of Mozambique and established long-lasting settlements on Zanzibar, Mombasa and other parts of the coast. The
dynasty lost power during a succession struggle that started in 1712 and fell after a prolonged period of civil war.
</item 4>

<item 5>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 5>

<item 6>
Somalis
In 1975, the most prominent government reforms regarding family law in a Muslim country were set in motion in the Somali Democratic Republic, which put women
and men, including husbands and wives, on complete equal footing. The 1975 Somali Family Law gave men and women equal division of property between the husband
and wife upon divorce and the exclusive right to control by each spouse over his or her personal property.
</item 6>

<item 7>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 7>

<item 8>
History of South Sudan
The lack of formal authority was filled in the 1850s by a set of powerful merchant princes. In the east Muhammad Ahmad al-Aqqad controlled much land, but the
most powerful was Al-Zubayr Rahma Mansur who came to control the Bahr el Ghazal and other parts of South Sudan. Al-Zubayr was a merchant from Khartoum, who
hired his own private army and marched south.
</item 8>

<item 9>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 9>

<item 10>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 10>

<item 11>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 11>

<item 12>
Somalis
Somalis (Somali: Soomaali, Arabic: صومال‎) are an ethnic group inhabiting the Horn of Africa (Somali Peninsula). The overwhelming majority of Somalis speak the
Somali language, which is part of the Cushitic branch of the Afro-Asiatic family. They are predominantly Sunni Muslim. Ethnic Somalis number around 16-20
million and are principally concentrated in Somalia (around 12.3 million), Ethiopia (4.6 million), Kenya (2.4 million), and Djibouti (464,600), with many also
residing in parts of the Middle East, North America and Europe.
</item 12>

<item 13>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 13>

<item 14>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 14>

<item 15>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 15>

<item 16>
Mint (facility)
At about the same time, coins and mints appeared independently in China and spread to Korea and Japan. The manufacture of coins in the Roman Empire, dating from
about the 4th century BC, significantly influenced later development of coin minting in Europe.
</item 16>

<item 17>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 17>

<item 18>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 18>

<item 19>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 19>

<item 20>
Coinage of India
The Gupta Empire produced large numbers of gold coins depicting the Gupta kings performing various rituals, as well as silver coins clearly influenced by those
of the earlier Western Satraps by Chandragupta II.
</item 20>
=== END ITEM id=1c7214ad0fd5120a ===
