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

=== ITEM id=5ab3d6b9ad8ecf15 ===
Gold sentences and facts:
Sentence 0: Danko Jones is a Canadian rock trio from Toronto, Ontario. The band consists of Danko Jones (vocals/guitar), John 'JC' Calabrese (bass guitar) and Rich Knox (drums). The band's rock music includes elements of punk and they are known for their humorous lyrics and energetic live shows.
  Fact 0.0: Danko Jones is a Canadian rock trio from Toronto, Ontario.
  Fact 0.1: The band Danko Jones consists of Danko Jones on vocals and guitar.
  Fact 0.2: The band Danko Jones consists of John 'JC' Calabrese on bass guitar.
  Fact 0.3: The band Danko Jones consists of Rich Knox on drums.
  Fact 0.4: The rock music of Danko Jones includes elements of punk.
  Fact 0.5: Danko Jones is known for humorous lyrics.
  Fact 0.6: Danko Jones is known for energetic live shows.
Sentence 1: Sleep Is The Enemy is the third studio album by Canadian rock band Danko Jones. The album was released on February 17, 2006 in Europe and February 21 in Canada. The album was released in the US on May 23. "She's Drugs" was featured in the Swedish vampire film "Frostbiten". "Baby Hates Me" served as the theme song for WWE Backlash.
  Fact 1.0: Sleep Is The Enemy is the third studio album by Canadian rock band Danko Jones.
  Fact 1.1: Sleep Is The Enemy was released on February 17, 2006 in Europe.
  Fact 1.2: Sleep Is The Enemy was released on February 21 in Canada.
  Fact 1.3: Sleep Is The Enemy was released in the US on May 23.
  Fact 1.4: 'She's Drugs' was featured in the Swedish vampire film 'Frostbiten'.
  Fact 1.5: 'Baby Hates Me' served as the theme song for WWE Backlash.
Sentence 2: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open air terminal, Gray Line Terminal.
  Fact 2.0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada.
  Fact 2.1: The Toronto Coach Terminal is located at 610 Bay Street, in the city's Downtown.
  Fact 2.2: The Toronto Coach Terminal is owned by Toronto Coach Terminal Inc.
  Fact 2.3: Toronto Coach Terminal Inc. is a wholly owned subsidiary of the Toronto Transit Commission (TTC).
  Fact 2.4: The TTC managed the station directly until July 8, 2012.
  Fact 2.5: On July 8, 2012, the Toronto Coach Terminal was leased out in its entirety to bus lines Coach Canada and Greyhound Canada.
  Fact 2.6: The lease of the Toronto Coach Terminal was for $1.2 million annually.
  Fact 2.7: The Toronto Coach Terminal opened in 1931 as the Gray Coach Terminal.
  Fact 2.8: The Art Deco style Gray Coach Terminal was home base for Gray Coach.
  Fact 2.9: Gray Coach was an interurban bus service then owned by the TTC.
  Fact 2.10: The Gray Coach Terminal replaced an earlier open air terminal, Gray Line Terminal.

Retrieved items:
<item 1>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 1>

<item 2>
Montclair-Boonton Line
Trains along the Montclair-Boonton Line heading eastward usually originate at Hackettstown, Mount Olive, Lake Hopatcong, Dover, or Montclair State University,
bound for either Hoboken Terminal or New York Penn Station.
</item 2>

<item 3>
Philadelphia
Philadelphia is also a major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in
Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia
Greyhound Terminal was the second busiest Greyhound terminal in the United States, after the Port Authority Bus Terminal in New York. Besides Greyhound, six
other bus operators provide service to the Center City Greyhound terminal: Bieber Tourways, Capitol Trailways, Martz Trailways, Peter Pan Bus Lines, Susquehanna
Trailways, and the bus division for New Jersey Transit. Other services include Megabus and Bolt Bus.
</item 3>

<item 4>
Armor for Sleep
Armor for Sleep was an American rock band from New Jersey, formed in 2001. They disbanded in 2009. Their final lineup consisted of lead vocalist, guitarist, and
songwriter Ben Jorgensen, lead guitarist PJ DeCicco, bassist Anthony DiIonno and drummer Nash Breen.
</item 4>

<item 5>
Bussen Trafikkselskap
Bussen Trafikkselskap was a Norwegian bus company that operated the "yellow" city bus in Kristiansand and surrounding areas Vennesla, Søgne and Songdalen. The
company had about 300 employees and operates on contract with Vest-Agder Kollektivtrafikk. Nettbuss Sør (blue buses) took over the local buses in Kristiansand
01.01.2011.
</item 5>

<item 6>
Teri Byrne
Byrne grew up in Atlanta and spent a lot of time in the stables in which her father raised Arabian horses. She devoted much of her time to speaking out against
cruelty to animals and the inhumane treatment of greyhounds and saddlebred horses. Byrne later graduated from Arizona State University with Honors in
Communication.
</item 6>

<item 7>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 7>

<item 8>
Seattle
Seattle is considered the home of grunge music, having produced artists such as Nirvana, Soundgarden, Alice in Chains, Pearl Jam, and Mudhoney, all of whom
reached international audiences in the early 1990s. The city is also home to such varied artists as avant-garde jazz musicians Bill Frisell and Wayne Horvitz,
hot jazz musician Glenn Crytzer, hip hop artists Sir Mix-a-Lot, Macklemore, Blue Scholars, and Shabazz Palaces, smooth jazz saxophonist Kenny G, classic rock
staples Heart and Queensrÿche, and alternative rock bands such as Foo Fighters, Harvey Danger, The Presidents of the United States of America, The Posies,
Modest Mouse, Band of Horses, Death Cab for Cutie, and Fleet Foxes. Rock musicians such as Jimi Hendrix, Duff McKagan, and Nikki Sixx spent their formative
years in Seattle.
</item 8>

<item 9>
Hyundai Aero City
The Hyundai Aero City (hangul:현대 에어로시티) is a heavy-duty single-decker bus built by Hyundai Motor Company and primarily used as a city bus and a intercity bus as
either a complete bus or a bus chassis. It is distinguishable by a front 'Aero City' badge, but the common Hyundai badge is usually on the rear. The model's
principal competitors is the Daewoo BS/BM bus series, but it also competed against the now-discontinued Kia AM bus series (originally Asia AM).
</item 9>

<item 10>
Streetlight Manifesto
Streetlight Manifesto is an American Ska punk band from New Brunswick, New Jersey formed in 2002. They released their first album, "Everything Goes Numb", which
was distributed by Victory Records, on August 26, 2003. The band headlined and sold out their first concert at Rutgers University in New Brunswick, New Jersey
on December 9, 2003. Several of Streetlight Manifesto's members were well known in the New Jersey third wave ska community for their roles in past ska punk
bands from that area, primarily Kalnoky's Catch 22 and fellow New Jersey band One Cool Guy.
</item 10>

<item 11>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 11>

<item 12>
Don't Stop Believin'
``Do n't Stop Believin '''was recorded by the cast of American television series, Glee. It is the first single released from the soundtrack of the series, Glee:
The Music, Volume 1 and was performed on the first episode of the initial season,`` Pilot''. A portion of the song was performed again in the episode ``The
Rhodes Not Taken ''. A second version was performed by the cast in the first season's finale episode,`` Journey to Regionals'', for the glee club's Regionals
competition; it is included in the EP soundtrack, Glee: The Music, Journey to Regionals. A third version was performed by Lea Michele as Rachel Berry in the
nineteenth episode of the fourth season of the show, ``Sweet Dreams ''; it was released as a single April 23, 2013. A fourth version was performed in the 2014
episode`` New Directions''. The Glee arrangement was adapted from Petra Haden's version. The ``Regionals Version ''earned a nomination for Grammy Award for Best
Pop Performance by a Duo or Group with Vocals for the 2011 ceremony.
</item 12>

<item 13>
Sleep Is the Enemy
Sleep Is The Enemy is the third studio album by Canadian rock band Danko Jones. The album was released on February 17, 2006 in Europe and February 21 in Canada.
The album was released in the US on May 23. "She's Drugs" was featured in the Swedish vampire film "Frostbiten". "Baby Hates Me" served as the theme song for
WWE Backlash.
</item 13>

<item 14>
Stansted Transit
Stansted Transit Buses Ltd was a bus operating company based in Braintree, with an outstation at Saffron Walden, United Kingdom.
</item 14>

<item 15>
New York City
New York City's public bus fleet is the largest in North America, and the Port Authority Bus Terminal, the main intercity bus terminal of the city, serves 7,000
buses and 200,000 commuters daily, making it the busiest bus station in the world.
</item 15>

<item 16>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 16>

<item 17>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 17>

<item 18>
Chasing Cars
The song was featured in the 2016 documentary Holy Hell about the 1980s West Hollywood cult Buddhafield and its allegedly manipulative and abusive leader. The
song plays on toward the end of the documentary as ex-members of the cult are seen dancing in a field and while crying. The song is referenced by Ed Sheeran in
his song ``All of the Stars ''. Grey's Anatomy Season 7, Episode 18,`` Song Beneath the Song'', featured characters singing ``Chasing Cars ''in a musical
episode.
</item 18>

<item 19>
Hellos and Goodbyes
Hellos & Goodbyes by Buck-O-Nine was released in 2000 on Offramp Records, and consists of fifteen tracks recorded at a live performance in Japan in 1999, plus
five previously unreleased studio tracks. This album features drummer Jeff Hawthorne, who became the band's permanent drummer in 1998, and bassist John Bell,
who joined the band just a few weeks prior to their tour of Japan. In fact, Bell's first live performances with the band were on this tour. The studio tracks
were recorded later in 1999, at the same studio where "Libido" was recorded. Offramp Records was a label started by singer Jon Pebsworth and his wife Laura. The
label also released an album by The Scrimmage Heroes, band Buck-O-Nine toured with on its last U.S. tour. The tour ended prematurely when John Bell became ill
and required emergency surgery.
</item 19>

<item 20>
José Antunes Sobrinho
In the original city plan, the interstate buses should also stop at the Central Station. Because of the growth of Brasília (and corresponding growth in the bus
fleet), today the interstate buses leave from the older interstate station (called Rodoferroviária), located at the western end of the Eixo Monumental. The
Central Bus Station also contains a main metro station. A new bus station was opened in July 2010. It is on Saída Sul (South Exit) near Parkshopping Mall and
with its metro station, and it's also an inter-state bus station, used only to leave the Federal District.
</item 20>
=== END ITEM id=5ab3d6b9ad8ecf15 ===

=== ITEM id=1dc1dd602182359f ===
Gold sentences and facts:
Sentence 0: Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College. While attending college, she entered the publishing industry at 19 as an intern for the magazine "High Times". She later returned to "High Times", serving as the magazine's managing editor until 2001 and then again from March 2006 to January 2007. From 2014–2016, Tsarfin was"High Times"' director of digital media.
  Fact 0.0: Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College.
  Fact 0.1: While attending college, Zena Tsarfin entered the publishing industry at 19 as an intern for the magazine 'High Times'.
  Fact 0.2: Zena Tsarfin later returned to 'High Times'.
  Fact 0.3: Zena Tsarfin served as the managing editor of 'High Times' until 2001.
  Fact 0.4: Zena Tsarfin served as the managing editor of 'High Times' again from March 2006 to January 2007.
  Fact 0.5: From 2014 to 2016, Zena Tsarfin was director of digital media at 'High Times'.
Sentence 1: Brooklyn College is a public college in Brooklyn, New York City. It is part of the City University of New York.
  Fact 1.0: Brooklyn College is a public college in Brooklyn, New York City.
  Fact 1.1: Brooklyn College is part of the City University of New York.

Retrieved items:
<item 1>
Alessandro Zezzos
He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of
the People".
</item 1>

<item 2>
Jill Bauman
Jill Bauman got her Bachelor of Arts from Adelphi University. She did her Graduate work at Adelphi University and Queens College. She is a Life Member of the
Art Students League of New York.
</item 2>

<item 3>
Maria Goranova
Maria Goranova (Bulgarian: Мария Горанова) is an associate professor of management at the University of Wisconsin Milwaukee. She conducts research on
shareholder empowerment and activism, corporate governance, and corporate strategy. She serves on the editorial board of Journal of Management, and is a member
of the Academy of Management, International Association for Business and Society, and Strategic Management Society. Her research has been published in a number
of leading journals including Strategic Management Journal, Organization Science, Academy of Management Perspectives, Journal of Business Research, and Academy
of Management Proceedings. She is also recipient of Distinguished Paper and Best Reviewer Awards from the Academy of Management.
</item 3>

<item 4>
University of Notre Dame
It also operates facilities in Chicago and Cincinnati for its executive MBA program. Additionally, the Alliance for Catholic Education program offers a Master
of Education program where students study at the university during the summer and teach in Catholic elementary schools, middle schools, and high schools across
the Southern United States for two school years.
</item 4>

<item 5>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 5>

<item 6>
Okinawa Institute of Science and Technology
The is an interdisciplinary graduate school located in Onna, Okinawa Prefecture, Japan. The school offers a 5-year PhD program in Science. Over half of the
faculty and students are recruited from outside Japan, and all education and research is conducted entirely in English.
</item 6>

<item 7>
Ozona High School
Ozona High School is a public high school located in Ozona, Texas (USA) and classified as a 2A school by the UIL. It is part of the Crockett County Consolidated
Common School District which covers all of Crockett County. Although the district is county-wide, the high school goes by Ozona. Ozona High School is known for
the Lion Band. Although there is a lack of an FFA, CDE and LDE program, there is a stock show and 4-H program that is strong in the community. In 2015, the
school was rated "Met Standard" by the Texas Education Agency.
</item 7>

<item 8>
Azam Taleghani
Born in Iran, Taleghani is the daughter of Ayatollah Mahmoud Taleghani. She served time in prison during the Pahlavi regime. After the Iranian Revolution she
was a member of the Iranian parliament, founded "Jame'e Zanan Mosalman" (Society of Muslim women), and published "Payam e Hajar" Weekly, an Islamic journal
about women and women's rights. In 2003 she protested against the death of Zahra Kazemi. Both in 2001 and 2009, Taleghani submitted her candidacy for Iran's
presidential elections, but, like all women's candidacies, her candidacy was rejected by Iran's Guardian Council .
</item 8>

<item 9>
The Education of Shelby Knox
The Education of Shelby Knox is 2005 documentary film that tells the coming-of-age story of public speaker and feminist Shelby Knox, a teenager who joins a
campaign for comprehensive sex education in the high schools of Lubbock, Texas. TEOSK was an official selection of the Sundance Film Festival in 2005 and aired
on PBS’ "P.O.V." series that same year. It was directed and produced by Marion Lipschutz and Rose Rosenblatt.
</item 9>

<item 10>
Sa-Hali Secondary School
Sa-Hali Secondary School is a public high school in Kamloops, British Columbia, Canada. It is a part of School District 73 Kamloops/Thompson. Sa-Hali serves
grades 8-12 and it operates on a two semester system.
</item 10>

<item 11>
Zadie Smith
Smith was born Sadie Smith in Willesden in the north-west London borough of Brent to a Jamaican mother, Yvonne Bailey, and an English father, Harvey Smith. At
the age of 14, she changed her name to Zadie.Smith's mother grew up in Jamaica, and emigrated to England in 1969. Smith's parents divorced when she was a
teenager. She has a half-sister, a half-brother, and two younger brothers (one is the rapper and stand-up comedian Doc Brown, and the other is the rapper Luc
Skyz). As a child, Smith was fond of tap dancing, and in her teenage years, she considered a career in musical theatre. While at university, Smith earned money
as a jazz singer, and wanted to become a journalist. Despite earlier ambitions, literature emerged as her principal interest.
</item 11>

<item 12>
Danuta Dmowska
Dmowska started fencing when she was ten years old. At first, she fought with foil but at the age of twelve she started training with épée. From 1997 to 2001,
Danuta Dmowska attended the XLV Lyceum in Warsaw, Poland.
</item 12>

<item 13>
Tilva Roš
Tilva Roš is a 2010 Serbian coming of age drama following a group of skaters from Bor, a small mining town in eastern part of Serbia, during their first summer
after finishing high school.
</item 13>

<item 14>
Natalie Turner
Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in
Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
</item 14>

<item 15>
Kasowitz Benson Torres
Kasowitz, Benson & Torres is a New York law firm founded in 1993. It employs 350 lawyers and maintains offices in several states. The firm focuses on product
liability litigation, corporate, family and employment law, as well as intellectual property, bankruptcy and creditors' rights. The firm's notable clients have
included Donald Trump, Robert DeNiro, Celanese, ArvinMeritor, Liggett Group, Enron, WorldCom and Mia Farrow.
</item 15>

<item 16>
Brite Divinity School
Brite Divinity School is affiliated with and located at Texas Christian University. It is also affiliated with the Christian Church (Disciples of Christ). Along
with being accredited by the Christian Church (Disciples of Christ), Brite is approved by the University Senate of the United Methodist Church and receives
support for its Baptist Studies program from the Cooperative Baptist Fellowship. About thirty different denominations are represented in the student body of
Brite, with the largest two usually being members of the Disciples of Christ and the United Methodist Churches. The current 20 full-time faculty members
represent several different denominations.
</item 16>

<item 17>
Pangasinan School of Arts and Trades
Pangasinan School of Arts and Trades, also referred to as PSAT, is a government institution of technical vocation education and training higher learning located
in Alvear Street, Lingayen, Pangasinan, Philippines. PSAT is duly registered by the Technical Education and Skills Development Authority. All PSAT programs are
accredited by the Technical Education and Skills Development Authority (TESDA).
</item 17>

<item 18>
Joan Shorenstein
In 1985 Joan Shorenstein died of breast cancer and the following year, her parents donated $5 million to Harvard University to establish what is now known as
the Shorenstein Center on Media, Politics and Public Policy. It is currently run by the former Senior Vice President and Deputy Publisher of the "Los Angeles
Times," Nicco Mele.
</item 18>

<item 19>
Gerald Rosenfeld
Gerald Rosenfeld is an American businessman, academic, and investment banker. He is well known as the former Head of Investment Banking of Lazard and as the
former CEO of Rothschild North-America from 2000 to 2007. He is currently an Adjunct Professor of Finance at New York University Stern School of Business,
teaching in their Executive Education Open Enrollment program, Integrated Law and Business Financial Risk Management. Until February 2011, Rosenfeld continued
to work at Rothschild in the capacity of senior advisor. In 2011, he returned to Lazard as a senior executive.
</item 19>

<item 20>
Zorro and Son
Zorro and Son is an American television Western based on the character Zorro that aired on CBS. Created by Walt Disney Television, the series stars Henry Darrow
as Zorro (Don Diego) and Paul Regina as his son Zorro Jr. (Don Carlos).
</item 20>

<item 21>
Roshni Nadar
Roshni Nadar grew up in Delhi, studied in Vasant Valley School and graduated from Northwestern University majoring in Communication with a focus on
Radio/TV/Film. She also graduated with a Masters in Business Administration having a focus on Social Enterprise Management and Strategy from the Kellogg School
of Management. She worked in various companies as a producer before joining HCL. Within a year of her joining HCL, she was elevated as executive director and
CEO of HCL Corporation.
</item 21>

<item 22>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 22>

<item 23>
United States Society for Education through Art
The United States Society for Education through Art (USSEA) is an American national association whose members work in curriculum development, teaching and
research related to art education and cultural differences, and who share interests in art educational content and strategies which promote tolerance and
appreciation of the arts of non-mainstream cultural peoples. The mission of the society is to promote greater understanding and respect for learners from all
ethnic, minority, and socio-cultural backgrounds through research, art curricula, instruction, and practices that are inclusive and culturally sensitive.
</item 23>

<item 24>
Tsibritsa
The Tsibritsa (, pronounced ; also transliterated as "Cibrica", "Tzibritza"; ) is a river in the western Danubian Plain of northern Bulgaria and a right
tributary of the Danube. The river originates in the Shiroka Planina ("Wide Mountain") area of the Fore-Balkan Mountains near the Serbian border and flows in a
northeast direction diagonally through Montana Province. East of the village of Dolni Tsibar in Valchedram municipality, it flows into the Danube.
</item 24>

<item 25>
Yosyf Zisels
He was a member of the Ukrainian Helsinki group (UHG), involved in the samizdat movement, human rights activist, prominent activist in the Jewish movement in
Ukraine, and a political prisoner.
</item 25>

<item 26>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 26>

<item 27>
Stonesoup School
StoneSoup School was an alternative private school located in Crescent City, Florida in the United States. It was a member of the National Coalition of
Alternative Community Schools.
</item 27>

<item 28>
Vasant Dhar
Vasant Dhar is a professor at the Stern School of Business and the Center for Data Science at New York University, former Editor-in-Chief of the journal "Big
Data." and the founder of SCT Capital, one of the first machine-learning-based hedge funds in New York City in the 90s.
</item 28>

<item 29>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 29>

<item 30>
Mitzi Meyerson
She was born into a musical family in Chicago, Illinois, where she began her concert career at the age of seven. After completing her university and graduate
studies in Chicago and Oberlin, Ohio, she moved to London to co-found the ensemble Trio Sonnerie (with Monica Huggett and Sarah Cunningham), with whom she
performed and recorded extensively.
</item 30>

<item 31>
Westminster Choir College
Westminster Choir College is a residential conservatory of music located in Princeton, New Jersey, United States. Westminster Choir College educates students at
the undergraduate and graduate levels for musical careers in music education, voice performance, piano performance, organ performance, pedagogy, music theory
and composition, conducting, sacred music, and arts management; professional training in musical skills with an emphasis on performance is complemented by
studies in the liberal arts. All students study with Westminster's voice faculty, the largest voice faculty in the world. The school's proximity to New York
City and Philadelphia provides students with easy access to the musical resources of both cities.
</item 31>

<item 32>
Sandy High School
Sandy High School (formerly known as Sandy Union High School) is a public high school in Sandy, Oregon, United States, established in 1917. Originally located
in a two-story schoolhouse, the high school was given its own standalone brick structure, used now as Cedar Ridge Middle School, in 1923, to accommodate a
growing student body as the Portland metropolitan area and surrounding cities expanded in population.
</item 32>

<item 33>
Elza Ibrahimova
She also composed romances, Sonatas and Quartets. The composer's works "Ey vətən" (sung by Rashid Behbudov) described Azerbaijan all over the world. She wrote
music to the hundreds of poems of Azerbaijan poets and tens of poetic examples in Russian.
</item 33>

<item 34>
Ella Spira
Ella Spira is a composer based in London, United Kingdom. Spira co-founded the Production Company 'Sisters Grimm', alongside former Royal Ballet ballerina
Pietra Mello-Pittman. Spira writes and composes music for ballet and film, and also works as an arranger making dance remixes for popular UK artists. She was
born in Gloucester, and was mentored by film composer David Arnold.
</item 34>

<item 35>
Friends School Mullica Hill
Friends School Mullica Hill is accredited by the Middle States Association of Colleges and Schools, Commission on Elementary Schools, and is a member of the
National Association of Independent Schools, the Association of Delaware Valley Independent Schools and the New Jersey Association of Independent Schools.
</item 35>

<item 36>
TEMSA
TEMSA Global is a coach, bus and light truck manufacturer located in Adana, Turkey. The company is part of the Sabancı Group, a large Turkish industrial and
commercial conglomerate. TEMSA is a member of the Turkish Automotive Manufacturers Association. Temsa's Adana plant has an annual production capacity of 11,500
vehicles; 4,000 buses and coaches and 7,500 light trucks.
</item 36>

<item 37>
Indian River Charter High School
Founded in 1998, Indian River Charter High School enrolls 750 students in grades 9 through 12. Located next door to Indian River State College’s Mueller Campus,
students are encouraged to participate in dual enrollment. IRCHS has regularly rated an “A” or “B” school by Florida’s School Rating System and has been the
highest rated high school in Indian River County for the past ten years. Students shoulder a great deal of responsibility within the school environment, from
the open campus, to Homebase expectations, and participation in community projects such as cultural events, government meetings, and volunteer activities. Each
student is expected to follow a seven point behavior contract in order to remain a student at IRCHS. All students, staff and board members are required to
submit to random drug testing in order to remain in the school.
</item 37>

<item 38>
Nuraliza Osman
Nuraliza Osman grew up in Singapore and was a top student and scholar at the [Methodist Girls School] where she won many accolades and excelled academically.
She then attended Victoria Junior College where she studied pre-medicine classes and French. Her studies in French took her to France where she studied briefly
prior to attending university. She is described by her peers as a funny, lovely, independent and determined person who was well-loved. At Methodist Girls School
and Victoria Junior College, she was known for her frank, honest and tomboyish image. Many were surprised at how feminine she became for the Miss Universe
competition.
</item 38>

<item 39>
Dimitar Zograf
Born in Samokov to the family of Hristo Dimitrov, the founder of the Samokov iconographic school, Dimitar was the elder brother of the better-known painter
Zahari Zograf. Dimitar was taught iconography by his father in his workshop and by his father's death in 1819 he was already an accomplished painter, taking the
leadership of his father's workshop and often working for the same monasteries and architects as his father.
</item 39>

<item 40>
Event Center Arena
Annually, the Event Center hosts the FIRST Robotics Competition Silicon Valley Regional. The San Jose State University Career Center also uses the arena to host
its fall and spring career fairs, which generally feature hundreds of potential employers for students of San José State University.
</item 40>

<item 41>
Zec Trinité
The ZEC Trinity is a "zone d'exploitation contrôlée" (controlled harvesting zone) (ZEC) in the municipality of the town of Baie-Trinité, in the Manicouagan
Regional County Municipality (RCM), in the administrative region of Côte-Nord (North Shore), in Quebec, in Canada.
</item 41>

<item 42>
Ulitsa Akademika Korolyova
Ulitsa Akademika Korolyova (, ) is a station of the Moscow Monorail. It is located in the Ostankino District of the North-Eastern Administrative Okrug of
Moscow.
</item 42>

<item 43>
Kamshad Kooshan
Since graduating from San Francisco State University and studying at American Conservatory of Theater, Kamshad Kooshan has written and directed three short
films, with the last one, The Last Illusion touring such venues as American Film Institute and UCLA Film & Television Archive. He has taught at the Graduate
Motion Picture & Video department of Academy of Art University in San Francisco for four years.
</item 43>

<item 44>
Early College High School (Salem, Oregon)
Early College High School is a high school in Salem, Oregon, United States that allows high school students to pursue college education early, similar to dual
enrollment programs. When the students begin their junior year they enter cohort 2, which means that they are starting half college classes and half high school
classes. By the time the student is in their senior year they are expected to be in cohort 3 (taking all college classes). Early College High School is located
on the campus of Chemeketa Community College.
</item 44>

<item 45>
Technical Education Center Osceola
The Technical Education Center Osceola (TECO) is an institution in unincorporated Osceola County, Florida, United States designed to train individuals for
entry-level employment and to improve current job skills for employed students. In August 1999 the "Professional And Technical High School (PATHS)" opened on
TECO’s Central Florida campus. PATHS allows high school students from all over the Osceola County School District to take advantage of TECO’s technical
programs.
</item 45>

<item 46>
Erin Pitt
Pitt was born in Hamilton, Ontario, one of six siblings. She has two sisters and three brothers. She has attended the Hamilton Academy of Performing Arts, where
she studies acting, singing and dancing, and has performed with the Hamilton City Ballet.
</item 46>

<item 47>
Summer School Teachers
Summer School Teachers is a 1974 feature film directed and written by Barbara Peeters and starring Candice Rialson. It is about three female friends who all
teach at a school over the summer.
</item 47>

<item 48>
Lijia Zhang
Lijia Zhang or Zhang Lijia (born in May 1, 1964 in Nanjing) is a writer, journalist and public speaker. She describes herself as a communicator between China
and the world and has given talks at conferences about contemporary China and lectured at many top universities including Stanford and Harvard and the
University of Sydney.
</item 48>

<item 49>
China Sunergy
China Sunergy () is a Chinese solar cell products manufacturer based in Nanjing, Jiangsu. The company specializes in creating solar cells from silicon wafers.
China Sunergy has a major customer base in China, but also sells their products internationally. On May 17 2007 the company began producing both monocrystalline
and multicrystalline silicon solar cells. In 2012 the annual production of the cells were 1 GW and PV modules 1.2 GW. After listing as a NASDAQ Company in 2007,
in 2013 May 23 China Sunergy opened its first international manufacturing base in Turkey. Turkey factory has the biggest solar cell and module capacity among
both in Turkey and Europe. CSUN currently is the only Chinese solar cells and module manufacturer with a manufacturing base in Europe. Located in Tuzla Free
Trade Zone, Istanbul, CSUN (Turkey) is in progress of building its second factory in Turkey within 2015. CSUN has been recognized as a Tier 1 module supplier by
the Bloomberg New Energy Finance (BENF) PV Module Maker Tiering System on 23 March 2014.
</item 49>

<item 50>
Torah Temimah Primary School
The (Avigdor Hirsch) Torah Temimah Primary School, located in the former Dollis Hill Synagogue, is a one form entry Voluntary Aided maintained primary school in
the London Borough of Brent. It is a strictly Orthodox Jewish single-sex primary school for up to 204 boys aged 3–11. The school includes a Nursery.
</item 50>

<item 51>
Roza Eskenazi
Eskenazi was born Sarah Skinazi to an impoverished Sephardic Jewish family in Istanbul, in the Constantinople Vilayet of the Ottoman Empire. Throughout her
career she hid her real date of birth, and claimed to have been born in 1910. In fact, she was at least a decade older, and was likely born sometime between
1895 and 1897. Her father, Avram Skinazi, was a rag dealer. In addition to Roza, he and his wife Flora had two sons, Nisim, the eldest, and Sami.
</item 51>

<item 52>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 52>

<item 53>
Werner Erhard and Associates
Werner Erhard and Associates, also known as WE&A or as WEA, operated as a commercial entity from February 1981 until early 1991. It replaced Erhard Seminars
Training, Inc. as the vehicle for delivering the "est" training, and offered what some people refer to as personal and professional development programs.
Initially WE&A marketed and staged the "est" training (in the form of the "est" seminars and workshops), but in 1984 the est Training was replaced by a more
modern, briefer, rigorous and philosophical program based on Werner Erhard's teachings called "The Forum".
</item 53>

<item 54>
Mohammad Zubair Khan
Dr. Mohammad Zubair Khan has a doctorate in political economy from Johns Hopkins University. After working briefly for the World Bank, he worked at the
International Monetary Fund from 1981 to 1992, assigned to a wide range of countries, including industrial countries in northern Europe and Turkey, developing
countries in south Asia, the oil producing countries in the Middle East and countries in the South Pacific region.
</item 54>

<item 55>
Sierra Linda High School
Sierra Linda High School is a high school located in the west part of Phoenix, Arizona, USA, administered by the Tolleson Union High School District. It had
1,787 students as of October 1, 2013. It opened in 2008; due to facility issues, students attended the first semester of classes at La Joya Community High
School, then moved into the campus in January 2009. Students of the 2012 cohort were the first graduating class, with approximately 355 students.
</item 55>

<item 56>
Safari School
Safari School is a BBC Two reality television series presented by Dr Charlotte Uhlenbroek in which eight celebrities take part in a four-week ranger training
course in the Shamwari Game Reserve in South Africa.
</item 56>

<item 57>
Boğaziçi University
Boğaziçi University (also known as Bosphorus University, , "Boğaziçi" literally meaning Bosphorus in Turkish) is a major research university located on the
European side of the Bosphorus strait in Istanbul, Turkey. It has four faculties and two schools offering undergraduate degrees, and six institutes offering
graduate degrees. The language of instruction is English.
</item 57>

<item 58>
Zhen Zhen
Zhen Zhen () is a female giant panda born on August 3, 2007 to Bai Yun and Gao Gao at the San Diego Zoo. Her name means "Precious". She is Bai Yun's fourth cub,
and Gao Gao's third. Zhen Zhen has one half sibling, Hua Mei, and four full siblings, Mei Sheng, Su Lin, Yun Zi, and Xiao Liwu. Like her full siblings, Zhen
Zhen was conceived via natural mating.
</item 58>

<item 59>
Olivera Katarina
As a child, Olivera Katarina attended piano and ballet lessons. In 1959, she went to Paris and enrolled the Alliance Française school in order to improve her
French language skills. Olivera Katarina initially enrolled the University of Belgrade Faculty of Law before switching to the Faculty of Dramatic Arts. Among
her mates at the Faculty of Dramatic Arts were Milena Dravić and Petar Kralj.
</item 59>

<item 60>
WHRZ-LP
WHRZ-LP (104.1 FM) also known as The Z, is a non-commercial low-power FM radio station located in Spartanburg, South Carolina. The station is licensed by the
FCC to broadcast with an ERP of 47 watts (.047 kW).
</item 60>

<item 61>
Simply Sapney
Simply Sapney is an Indian television drama series that aired on Zee Next based on the lives of four girls who come to work at a Hotel Tropical Paradise and how
their lives get change.
</item 61>

<item 62>
Frankfurt
Frankfurt hosts two universities and several specialist schools. The two business schools are Goethe University Frankfurt's Goethe Business School and Frankfurt
School of Finance & Management.
</item 62>

<item 63>
Allison Fonte
After her stint with "the New Mickey Mouse Club", Allison attended Stanford University and was a founding partner in a creative firm in New York City called
Pompei A.D. She spun off part of that company into Allison Fonte Public Relations, also in New York. Allison attended the New Mouseketeers' reunion in May 2001,
along with eight other 1970s Mouseketeers.
</item 63>

<item 64>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 64>

<item 65>
Tiny Furniture
Tiny Furniture is a 2010 American independent comedy-drama film written, directed by, and starring Lena Dunham. The film premiered at South by Southwest, where
it won the award for Best Narrative Feature, screened at such festivals as Maryland Film Festival, and was released theatrically in the United States on
November 12, 2010. Dunham’s own mother, the artist Laurie Simmons, plays Aura’s mother, while her real sister, Grace, plays Aura’s on-screen sibling. The actors
Jemima Kirke and Alex Karpovsky would also appear in Dunham's television series "Girls".
</item 65>

<item 66>
University of Buckingham
The University of Buckingham (UB) is a non-profit, private university in the UK and the oldest of the country's five private universities. It is located in
Buckingham, England, and was founded as the University College at Buckingham (UCB) in 1973, admitting its first students in 1976. It was granted university
status by royal charter in 1983. Buckingham offers bachelor's degrees, master's degrees and doctoral degrees through five "schools" (or faculties) of study.
</item 66>

<item 67>
Pfrang Association
Pfrang Association (also known as Pfrang) is a charitable organization based in Nanjing, China which raises money to assist with the education of children in
the poor and rural regions of Jiangsu Province. Its aim is to help overcome social inequality and as a result break the cycle of lack of education, poverty, and
crime.
</item 67>

<item 68>
Jerald Posman
Jerald Posman is Vice President for Administration and Finance at the City College of New York, a senior college of the City University of New York. Prior to
that, he served most recently as Senior Vice President and COO for six and a half years at York College, City University of New York. He received his
undergraduate degree in English Literature from the City College of New York and MBA from the Harvard Business School, Harvard University.
</item 68>

<item 69>
Zona Universitària station
Zona Universitària is a station in the Barcelona Metro and Trambaix networks, in the Les Corts district of Barcelona. It is currently the western terminus of
metro line L3 and L9. Also it's served by tram lines T1, T2 and T3. It is named after the Universitat de Barcelona campus of the same name.
</item 69>

<item 70>
Roger Kanet
Roger E. Kanet is an American professor, author and researcher. Before 1994, his work focused mainly on the Cold War, but now he looks at issues of nationalism
and Russian foreign policy. He has been the Associate Vice Chancellor and Chair of the Political Science Department at the University of Illinois at
Urbana-Champaign, and Dean of the School of International Studies at the University of Miami.
</item 70>

<item 71>
Denys Zacharopoulos
Denys Zacharopoulos (born 1952 in Athens, Greece) is an art historian and theorist. He works as Professor of Art History, author, and curator, amongst others at
the 48th Biennale in Venice (Italy) and documenta IX in Kassel (Germany).
</item 71>

<item 72>
Eugene Paul Nassar
Nassar was founder and former Director of the Ethnic Heritage Studies Center at Utica College. His Papers, which include many items—such as notices and reviews
of his work— are housed in the Archives of Utica College.
</item 72>

<item 73>
Yangtze Delta Universities Alliance
Yangtze Delta Universities Alliance is an alliance of eight prestigious universities located in east China. It was established in 2005.
</item 73>

<item 74>
Chun Nan Jun
Chun Nan Jun (CNJ) is the common name for the company also called Ziyang Nanjun Automobile Co., Ltd and Sichuan Nanjun Automobile Co., Ltd; it is a Chinese
truck manufacturer based in Yanjiang, Ziyang, Sichuan, with over 3,200 employees. Ziyang Nanjun Automobile produces heavy, medium and light duty trucks and mini
trucks as well as large, medium and light buses. Annual production capacity is 150,000 automobiles presently, ranking the 19th in China's auto industry and the
second in China's commercial vehicle industry.
</item 74>

<item 75>
Service High School
Robert Service High School is a public high school in Anchorage, Alaska. It had an enrollment of 1,779 students as of August 2, 2016. Serving grades 9 through
12, the school was named for the poet Robert W. Service. Part of the Anchorage School District, the school opened in 1971 and was the last of four high schools
built by the district (its lineal predecessor, the Anchorage Independent School District) within a decade. Service High originally operated as Service-Hanshew;
as was the case common within Anchorage during that time, junior and senior high schools shared a single building. Included in the case with other junior-senior
high schools in Anchorage, a separate structure was built to educate the junior student body and referred as Hanshew Middle School in the period of the 1980s
oil glut. This is located approximately two miles west of Service along the Lake Otis Parkway. The school completed a partial renovation in 2005. The official
school colors are green and gold, and its mascot is the cougar. Service High School's current principal is Frank Hauser.
</item 75>

<item 76>
Zena Tsarfin
Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College. While attending college, she entered the publishing industry
at 19 as an intern for the magazine "High Times". She later returned to "High Times", serving as the magazine's managing editor until 2001 and then again from
March 2006 to January 2007. From 2014–2016, Tsarfin was"High Times"' director of digital media.
</item 76>

<item 77>
Leslie Kirwan
Leslie A. Kirwan is an American government official and college administrator who currently serves as the Faculty of Arts and Sciences Dean for Administration
and Finance at Harvard University.
</item 77>

<item 78>
Zhdanov Doctrine
The Zhdanov Doctrine (also called Zhdanovism or Zhdanovshchina; ) was a Soviet cultural doctrine developed by Central Committee secretary Andrei Zhdanov in
1946. It proposed that the world was divided into two camps: the "imperialistic", headed by the United States; and "democratic", headed by the Soviet Union. The
main principle of the Zhdanov doctrine was often summarized by the phrase "The only conflict that is possible in Soviet culture is the conflict between good and
best". Zhdanovism soon became a Soviet cultural policy, meaning that Soviet artists, writers and intelligentsia in general had to conform to the party line in
their creative works. Under this policy, artists who failed to comply with the government's wishes risked persecution. The policy remained in effect until the
death of Joseph Stalin in 1953.
</item 78>

<item 79>
Alexander Military Law Academy
Alexander Military Law Academy () (1867–1917) was an educational institution in Russian Empire that provided military law education for officers of Russian Army
and Fleet. It was established in 1867 and named after his founder, Emperor Alexander II of Russia in 1908. The Academy was situated in St. Petersburg by 96
Moika Embankment, along with many other institutions of military education.
</item 79>

<item 80>
Xarabank
Xarabank is a prime time talk show produced by Where's Everybody that airs every Friday on the Maltese national television station TVM. The show is presented by
Peppi Azzopardi and Mark Laurence Zammit. Various topics are discussed, from politics to hobbies.
</item 80>

<item 81>
Zec de la Rivière-Nouvelle
The Zec de la Rivière-Nouvelle (River Nova) is a "zone d'exploitation contrôlée" (controlled harvesting zone) (zec) in the unorganized territory of
Rivière-Nouvelle, in Avignon Regional County Municipality, in the administrative region Gaspésie-Îles-de-la-Madeleine, in Quebec, in Canada. The main purpose of
the ZEC is the management of salmon fishing.
</item 81>

<item 82>
Binnaz Uslu
Binnaz Uslu (born March 12, 1985 in Ankara) is a retired Turkish middle-distance and long-distance runner. She was banned from sport for life in 2014, after her
second doping violation. The tall athlete at is a member of Enkaspor athletics team, where she was coached by Yahya Sevüktekin. Uslu is a student at the Gazi
Üniversitesi in Ankara.
</item 82>

<item 83>
Hephzibah High School
Hephzibah High School is a high school located in south Richmond County in the town of Hephzibah, Georgia, United States. It is the largest high school, by
attendance, in the Richmond County School System. It is located in a rural area and its students generally live in a rural or suburban setting.
</item 83>

<item 84>
Zaranna
Zaranna is a village in the administrative district of Gmina Strzelce, within Kutno County, Łódź Voivodeship, in central Poland. It lies approximately north of
Kutno and north of the regional capital Łódź.
</item 84>

<item 85>
Ken Hachikian
He received his BA in Economics and MBA from Harvard University. As a financial and operating executive, he worked for 9 years with The Boston Consulting Group,
advising Fortune 1000 companies on corporate, financial and operational strategies. From 1991 to 1994, Hachikian served as President of LINC Scientific Leasing,
Inc., and, from 1983 to 1989, as President and CEO of Wellesley Medical Management, Inc. He is the Board Chairman of the Cambridge Heart, Inc.
</item 85>

<item 86>
Erich Zakowski
Erich Zakowski (born 25 November 1934 in East Prussia) is a German master mechanic, and the founder and longtime head of the Zakspeed racing team.
</item 86>

<item 87>
Bella Vista High School
Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California
Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in
Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18,
2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the
school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
</item 87>

<item 88>
Katia Tchenko
Katia Tchenko (born 8 May 1947) is a French actress. She has appeared in more than 100 films and television shows since 1967. In 1999 she was a member of the
jury at the 21st Moscow International Film Festival.
</item 88>

<item 89>
Tzelafon
Tzelafon () is a moshav in central Israel. Located to the north of Beit Shemesh, it falls under the jurisdiction of Mateh Yehuda Regional Council. In it had a
population of .
</item 89>

<item 90>
Karen Sillas
The daughter of a Greek father and a Swedish mother, Sillas was born in Brooklyn and graduated from the Acting Conservatory of the State University of New York
at Purchase (SUNY Purchase).
</item 90>

<item 91>
Matej Sternen
Sternen was born in Verd, now part of the Carniolan municipality of Vrhnika, then part of the Austro-Hungarian Empire. He attended the secondary school in Krško
and attended technical school in Graz between 1888 and 1891. After finishing the school in Graz, he enrolled at the Academy of Fine Arts in Vienna. In 1897 he
left Vienna for Munich, where he studied at Anton Ažbe's private art school. He lived and worked in the Bavarian capital until Ažbe's death in 1905.
</item 91>

<item 92>
Martha Graham Center of Contemporary Dance
Martha Graham Center of Contemporary Dance is located in New York City and is the headquarters to the Martha Graham School of Contemporary Dance and the Martha
Graham Dance Company, which is the oldest continually performing dance company in the world. The School is focused on teaching Graham's technique; some of its
faculty were trained by Graham herself.
</item 92>

<item 93>
Arna Selznick
Arna Selznick is a Canadian director and artist, known for directing Nelvana's 1985 animated film "The Care Bears Movie". Arna owns and operates a studio called
Dancingmonkeys with her husband/partner John van Bruggen.
</item 93>

<item 94>
Schmidt Ocean Institute
The Schmidt Ocean Institute is a non-profit private foundation focused on oceanography, founded in March 2009 by Eric Schmidt and Wendy Schmidt. The Institute’s
goal is to advance ocean exploration, discovery, and knowledge using technological advances, data-rich observation and analysis, and open sharing of
information.
</item 94>

<item 95>
DeltaWomen
Delta Women is a non-governmental organization founded primarily to enable the women of Delta State, Nigeria. The organization advocates for women rights,
creates awareness and holds seminars on child abuse and campaigns on female sexual harassment in higher educational institutions.
</item 95>

<item 96>
Sheridan Snyder Tennis Center
The Sheridan Snyder Tennis Center at the University of Virginia opened in 1997 right next to Memorial Gymnasium. The 13-court facility showcases Virginia's
men's and women's tennis teams.
</item 96>

<item 97>
Brock Zeman
Brock Zeman is a singer-songwriter from the Ottawa Valley based in Carleton Place, Ontario, Canada. He has released twelve albums and a live DVD/digital audio
release called The Pinball Sessions. He is known as a prolific performer having given more than two hundred live performances across North America every year
for the last decade.
</item 97>

<item 98>
Stozhary
Festival Stozhary is the international actors film festival which takes place in Kiev, Ukraine. The name of the festival is an Old Slavonic counterpart for the
asterism of Pleiades. In the mythology of ancient Greece Pleiads were the 7 beautiful daughters of the Titan Atlas and the sea-nymph Pleione. Turned into 7
birds by Zeus they later became 7 bright stars, which formed beautiful constellation.
</item 98>

<item 99>
Yasyn Khamid
Yasyn Khamid (; born 10 January 1993 in Kharkiv, Ukraine) is a professional Ukrainian football striker of Egyptian descent who last played for Zira FK in the
Azerbaijan Premier League.
</item 99>

<item 100>
Sophia Batchelor
Sophia Batchelor (born 20 April 1995 in Canterbury, New Zealand) is a swimmer from New Zealand who competed at the 2013 World Aquatics Championships. In 2013,
she enrolled at the University of California, Berkeley, but has since enrolled at the University of Florida.
</item 100>
=== END ITEM id=1dc1dd602182359f ===

=== ITEM id=be6e81191b666df3 ===
Gold sentences and facts:
Sentence 0: Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show. MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
  Fact 0.0: Mila Kunis voices Meg Griffin.
  Fact 0.1: Kunis won the role after auditions and a slight rewrite of the character.
  Fact 0.2: Kunis won the role in part due to her performance on That '70s Show.
  Fact 0.3: MacFarlane called Kunis back after her first audition and instructed her to speak slower.
  Fact 0.4: MacFarlane told Kunis to come back another time and enunciate more.
  Fact 0.5: Kunis claimed she had it under control, and MacFarlane hired her.
  Fact 0.6: Kunis described Meg Griffin as 'the scapegoat'.
  Fact 0.7: Kunis said Meg Griffin gets picked on a lot.
  Fact 0.8: Kunis said Meg Griffin is funny in being picked on.
  Fact 0.9: Kunis said Meg Griffin is like the middle child.
  Fact 0.10: Kunis said Meg Griffin is constantly in the state of being an awkward 14-year-old going through puberty.
  Fact 0.11: Kunis said Meg Griffin is in a perpetual mode of humiliation.
  Fact 0.12: Kunis said being Meg Griffin is fun.
Sentence 1: Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano (ex-fiancé) Nationality American
  Fact 1.0: Meg Griffin is a Family Guy character.
  Fact 1.1: Meg Griffin first appeared in 1998 in the Pilot Pitch of Family Guy (Early version).
  Fact 1.2: Meg Griffin first appeared in 'Death Has a Shadow' (Official version).
  Fact 1.3: Seth MacFarlane created Meg Griffin.
  Fact 1.4: Lacey Chabert voiced Meg Griffin in 1999–2000, 2011, and 2012.
  Fact 1.5: Mila Kunis has voiced Meg Griffin from 1999 to the present.
  Fact 1.6: Tara Strong provided the singing voice of Meg Griffin.
  Fact 1.7: Meg Griffin's occupation is high school student.
  Fact 1.8: Meg Griffin's father is Peter Griffin.
  Fact 1.9: Meg Griffin's mother is Lois Griffin.
  Fact 1.10: Meg Griffin's brothers include Chris Griffin and Stewie Griffin.
  Fact 1.11: Meg Griffin's family includes Brian Griffin, a dog.
  Fact 1.12: Meg Griffin's ex-fiancé is Dr. Michael Milano.
  Fact 1.13: Meg Griffin's nationality is American.

Retrieved items:
<item 1>
List of Family Guy cast members
The recurring guest voices include Adam Carolla as Death, Patrick Stewart as Susie Swanson, Scott Grimes as Kevin Swanson and Sanaa Lathan as Donna Tubbs Brown.
Previous recurring guests included Phyllis Diller in three episodes as Peter's Mother, Thelma, and Charles Durning as Peter's father, Francis. Both characters
have since died, but Durning returned once to play Francis as a ghost. Early in the show's run, Fred Willard and Jane Lynch had a recurring role as a family of
nudists. James Woods as James Woods.
</item 1>

<item 2>
Meg Griffin
Meg debuted on television when Family Guy debuted on Fox on January 31, 1999, with the episode ``Death Has a Shadow ''. Originally voiced by Lacey Chabert
during the first season, she has been voiced by Mila Kunis since season 2, although Chabert returned to voice Meg in`` Yug Ylimaf'' and ``Back to the Pilot ''.
</item 2>

<item 3>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is known for voicing the role of Lois Griffin on the
animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 3>

<item 4>
Family Guy (season 7)
Family Guy's seventh season first aired on the Fox network in sixteen episodes from September 28, 2008 to May 17, 2009 before being released as two DVD box sets
and syndicated. The animated television series follows the dysfunctional Griffin family (father Peter, mother Lois, daughter Meg, son Chris, baby Stewie and
their anthropomorphic dog Brian), who reside in the town of Quahog. The show features the voices of series creator Seth MacFarlane, Alex Borstein, Seth Green,
and Mila Kunis in the roles of the Griffin family. The executive producers for the seventh season were MacFarlane, Danny Smith, David Goodman and Chris
Sheridan. Goodman and Sheridan served as showrunners for season seven.
</item 4>

<item 5>
List of Family Guy cast members
Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show.
MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she
claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a
lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty
and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
</item 5>

<item 6>
List of Family Guy cast members
Lacey Chabert voiced Meg for the first production season (14 episodes), but, because of a contractual agreement, was never credited. Chabert left the series due
to time constraints with her acting role in Party of Five, as well as schoolwork. Norm Macdonald voiced the character of Death in a second season episode of
Family Guy. He was subsequently replaced by Adam Carolla in all other appearances. Jon Cryer originally voiced Kevin Swanson in his first appearance, before the
role was passed temporarily onto Seth MacFarlane. The character was written out of the series for several years, with Scott Grimes taking over the voice when
the character returned. Fairuza Balk was the original voice of high school bully Connie D'Amico until Lisa Wilhoit took over the character in the third season.
</item 6>

<item 7>
Meg Griffin
Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth
MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school
student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano
(ex-fiancé) Nationality American
</item 7>

<item 8>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is best known for voicing the role of Lois Griffin on
the animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 8>

<item 9>
Meg Griffin
Meg made her first appearance on television when Family Guy debuted on Fox on January 31, 1999, with the episode ``Death Has a Shadow ''. Originally voiced by
Lacey Chabert during the first season, she has been voiced by Mila Kunis since season 2, although Chabert returned to voice Meg in Yug Ylimaf and Back to the
Pilot.
</item 9>

<item 10>
List of Family Guy cast members
Alex Borstein voices Lois Griffin, Asian correspondent Tricia Takanawa, Loretta Brown and Lois' mother Barbara Pewterschmidt. Borstein was asked to provide a
voice for the pilot while she was working on MADtv. She had not met MacFarlane or seen any of his artwork and said it was ``really sight unseen ''. At the time,
Borstein performed in a stage show in Los Angeles, in which she played a redhead mother whose voice she had based on one of her cousins. The voice was
originally slower (and deeper for the original series), but when MacFarlane heard it, he replied`` Make it a little less fucking annoying... and speed it up, or
every episode will last four hours.''
</item 10>
=== END ITEM id=be6e81191b666df3 ===
