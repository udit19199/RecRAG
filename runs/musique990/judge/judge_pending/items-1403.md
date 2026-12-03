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

This file has 4 items.

=== ITEM id=9150904bfbb37473 ===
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
Dimitar Zograf
Born in Samokov to the family of Hristo Dimitrov, the founder of the Samokov iconographic school, Dimitar was the elder brother of the better-known painter
Zahari Zograf. Dimitar was taught iconography by his father in his workshop and by his father's death in 1819 he was already an accomplished painter, taking the
leadership of his father's workshop and often working for the same monasteries and architects as his father.
</item 1>

<item 2>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 2>

<item 3>
China Sunergy
China Sunergy () is a Chinese solar cell products manufacturer based in Nanjing, Jiangsu. The company specializes in creating solar cells from silicon wafers.
China Sunergy has a major customer base in China, but also sells their products internationally. On May 17 2007 the company began producing both monocrystalline
and multicrystalline silicon solar cells. In 2012 the annual production of the cells were 1 GW and PV modules 1.2 GW. After listing as a NASDAQ Company in 2007,
in 2013 May 23 China Sunergy opened its first international manufacturing base in Turkey. Turkey factory has the biggest solar cell and module capacity among
both in Turkey and Europe. CSUN currently is the only Chinese solar cells and module manufacturer with a manufacturing base in Europe. Located in Tuzla Free
Trade Zone, Istanbul, CSUN (Turkey) is in progress of building its second factory in Turkey within 2015. CSUN has been recognized as a Tier 1 module supplier by
the Bloomberg New Energy Finance (BENF) PV Module Maker Tiering System on 23 March 2014.
</item 3>

<item 4>
Sierra Linda High School
Sierra Linda High School is a high school located in the west part of Phoenix, Arizona, USA, administered by the Tolleson Union High School District. It had
1,787 students as of October 1, 2013. It opened in 2008; due to facility issues, students attended the first semester of classes at La Joya Community High
School, then moved into the campus in January 2009. Students of the 2012 cohort were the first graduating class, with approximately 355 students.
</item 4>

<item 5>
Roza Eskenazi
Eskenazi was born Sarah Skinazi to an impoverished Sephardic Jewish family in Istanbul, in the Constantinople Vilayet of the Ottoman Empire. Throughout her
career she hid her real date of birth, and claimed to have been born in 1910. In fact, she was at least a decade older, and was likely born sometime between
1895 and 1897. Her father, Avram Skinazi, was a rag dealer. In addition to Roza, he and his wife Flora had two sons, Nisim, the eldest, and Sami.
</item 5>

<item 6>
Allison Fonte
After her stint with "the New Mickey Mouse Club", Allison attended Stanford University and was a founding partner in a creative firm in New York City called
Pompei A.D. She spun off part of that company into Allison Fonte Public Relations, also in New York. Allison attended the New Mouseketeers' reunion in May 2001,
along with eight other 1970s Mouseketeers.
</item 6>

<item 7>
Summer School Teachers
Summer School Teachers is a 1974 feature film directed and written by Barbara Peeters and starring Candice Rialson. It is about three female friends who all
teach at a school over the summer.
</item 7>

<item 8>
Safari School
Safari School is a BBC Two reality television series presented by Dr Charlotte Uhlenbroek in which eight celebrities take part in a four-week ranger training
course in the Shamwari Game Reserve in South Africa.
</item 8>

<item 9>
Zadie Smith
Smith was born Sadie Smith in Willesden in the north-west London borough of Brent to a Jamaican mother, Yvonne Bailey, and an English father, Harvey Smith. At
the age of 14, she changed her name to Zadie.Smith's mother grew up in Jamaica, and emigrated to England in 1969. Smith's parents divorced when she was a
teenager. She has a half-sister, a half-brother, and two younger brothers (one is the rapper and stand-up comedian Doc Brown, and the other is the rapper Luc
Skyz). As a child, Smith was fond of tap dancing, and in her teenage years, she considered a career in musical theatre. While at university, Smith earned money
as a jazz singer, and wanted to become a journalist. Despite earlier ambitions, literature emerged as her principal interest.
</item 9>

<item 10>
Ozona High School
Ozona High School is a public high school located in Ozona, Texas (USA) and classified as a 2A school by the UIL. It is part of the Crockett County Consolidated
Common School District which covers all of Crockett County. Although the district is county-wide, the high school goes by Ozona. Ozona High School is known for
the Lion Band. Although there is a lack of an FFA, CDE and LDE program, there is a stock show and 4-H program that is strong in the community. In 2015, the
school was rated "Met Standard" by the Texas Education Agency.
</item 10>

<item 11>
Werner Erhard and Associates
Werner Erhard and Associates, also known as WE&A or as WEA, operated as a commercial entity from February 1981 until early 1991. It replaced Erhard Seminars
Training, Inc. as the vehicle for delivering the "est" training, and offered what some people refer to as personal and professional development programs.
Initially WE&A marketed and staged the "est" training (in the form of the "est" seminars and workshops), but in 1984 the est Training was replaced by a more
modern, briefer, rigorous and philosophical program based on Werner Erhard's teachings called "The Forum".
</item 11>

<item 12>
Kamshad Kooshan
Since graduating from San Francisco State University and studying at American Conservatory of Theater, Kamshad Kooshan has written and directed three short
films, with the last one, The Last Illusion touring such venues as American Film Institute and UCLA Film & Television Archive. He has taught at the Graduate
Motion Picture & Video department of Academy of Art University in San Francisco for four years.
</item 12>

<item 13>
Karen Sillas
The daughter of a Greek father and a Swedish mother, Sillas was born in Brooklyn and graduated from the Acting Conservatory of the State University of New York
at Purchase (SUNY Purchase).
</item 13>

<item 14>
Natalie Turner
Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in
Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
</item 14>

<item 15>
Stonesoup School
StoneSoup School was an alternative private school located in Crescent City, Florida in the United States. It was a member of the National Coalition of
Alternative Community Schools.
</item 15>

<item 16>
Alexander Military Law Academy
Alexander Military Law Academy () (1867–1917) was an educational institution in Russian Empire that provided military law education for officers of Russian Army
and Fleet. It was established in 1867 and named after his founder, Emperor Alexander II of Russia in 1908. The Academy was situated in St. Petersburg by 96
Moika Embankment, along with many other institutions of military education.
</item 16>

<item 17>
Service High School
Robert Service High School is a public high school in Anchorage, Alaska. It had an enrollment of 1,779 students as of August 2, 2016. Serving grades 9 through
12, the school was named for the poet Robert W. Service. Part of the Anchorage School District, the school opened in 1971 and was the last of four high schools
built by the district (its lineal predecessor, the Anchorage Independent School District) within a decade. Service High originally operated as Service-Hanshew;
as was the case common within Anchorage during that time, junior and senior high schools shared a single building. Included in the case with other junior-senior
high schools in Anchorage, a separate structure was built to educate the junior student body and referred as Hanshew Middle School in the period of the 1980s
oil glut. This is located approximately two miles west of Service along the Lake Otis Parkway. The school completed a partial renovation in 2005. The official
school colors are green and gold, and its mascot is the cougar. Service High School's current principal is Frank Hauser.
</item 17>

<item 18>
Torah Temimah Primary School
The (Avigdor Hirsch) Torah Temimah Primary School, located in the former Dollis Hill Synagogue, is a one form entry Voluntary Aided maintained primary school in
the London Borough of Brent. It is a strictly Orthodox Jewish single-sex primary school for up to 204 boys aged 3–11. The school includes a Nursery.
</item 18>

<item 19>
Zaranna
Zaranna is a village in the administrative district of Gmina Strzelce, within Kutno County, Łódź Voivodeship, in central Poland. It lies approximately north of
Kutno and north of the regional capital Łódź.
</item 19>

<item 20>
Zona Universitària station
Zona Universitària is a station in the Barcelona Metro and Trambaix networks, in the Les Corts district of Barcelona. It is currently the western terminus of
metro line L3 and L9. Also it's served by tram lines T1, T2 and T3. It is named after the Universitat de Barcelona campus of the same name.
</item 20>

<item 21>
Yasyn Khamid
Yasyn Khamid (; born 10 January 1993 in Kharkiv, Ukraine) is a professional Ukrainian football striker of Egyptian descent who last played for Zira FK in the
Azerbaijan Premier League.
</item 21>

<item 22>
Frankfurt
Frankfurt hosts two universities and several specialist schools. The two business schools are Goethe University Frankfurt's Goethe Business School and Frankfurt
School of Finance & Management.
</item 22>

<item 23>
Olivera Katarina
As a child, Olivera Katarina attended piano and ballet lessons. In 1959, she went to Paris and enrolled the Alliance Française school in order to improve her
French language skills. Olivera Katarina initially enrolled the University of Belgrade Faculty of Law before switching to the Faculty of Dramatic Arts. Among
her mates at the Faculty of Dramatic Arts were Milena Dravić and Petar Kralj.
</item 23>

<item 24>
Sa-Hali Secondary School
Sa-Hali Secondary School is a public high school in Kamloops, British Columbia, Canada. It is a part of School District 73 Kamloops/Thompson. Sa-Hali serves
grades 8-12 and it operates on a two semester system.
</item 24>

<item 25>
Bella Vista High School
Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California
Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in
Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18,
2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the
school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
</item 25>

<item 26>
Sandy High School
Sandy High School (formerly known as Sandy Union High School) is a public high school in Sandy, Oregon, United States, established in 1917. Originally located
in a two-story schoolhouse, the high school was given its own standalone brick structure, used now as Cedar Ridge Middle School, in 1923, to accommodate a
growing student body as the Portland metropolitan area and surrounding cities expanded in population.
</item 26>

<item 27>
Simply Sapney
Simply Sapney is an Indian television drama series that aired on Zee Next based on the lives of four girls who come to work at a Hotel Tropical Paradise and how
their lives get change.
</item 27>

<item 28>
Stozhary
Festival Stozhary is the international actors film festival which takes place in Kiev, Ukraine. The name of the festival is an Old Slavonic counterpart for the
asterism of Pleiades. In the mythology of ancient Greece Pleiads were the 7 beautiful daughters of the Titan Atlas and the sea-nymph Pleione. Turned into 7
birds by Zeus they later became 7 bright stars, which formed beautiful constellation.
</item 28>

<item 29>
Azam Taleghani
Born in Iran, Taleghani is the daughter of Ayatollah Mahmoud Taleghani. She served time in prison during the Pahlavi regime. After the Iranian Revolution she
was a member of the Iranian parliament, founded "Jame'e Zanan Mosalman" (Society of Muslim women), and published "Payam e Hajar" Weekly, an Islamic journal
about women and women's rights. In 2003 she protested against the death of Zahra Kazemi. Both in 2001 and 2009, Taleghani submitted her candidacy for Iran's
presidential elections, but, like all women's candidacies, her candidacy was rejected by Iran's Guardian Council .
</item 29>

<item 30>
Sophia Batchelor
Sophia Batchelor (born 20 April 1995 in Canterbury, New Zealand) is a swimmer from New Zealand who competed at the 2013 World Aquatics Championships. In 2013,
she enrolled at the University of California, Berkeley, but has since enrolled at the University of Florida.
</item 30>

<item 31>
Maria Goranova
Maria Goranova (Bulgarian: Мария Горанова) is an associate professor of management at the University of Wisconsin Milwaukee. She conducts research on
shareholder empowerment and activism, corporate governance, and corporate strategy. She serves on the editorial board of Journal of Management, and is a member
of the Academy of Management, International Association for Business and Society, and Strategic Management Society. Her research has been published in a number
of leading journals including Strategic Management Journal, Organization Science, Academy of Management Perspectives, Journal of Business Research, and Academy
of Management Proceedings. She is also recipient of Distinguished Paper and Best Reviewer Awards from the Academy of Management.
</item 31>

<item 32>
Zena Tsarfin
Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College. While attending college, she entered the publishing industry
at 19 as an intern for the magazine "High Times". She later returned to "High Times", serving as the magazine's managing editor until 2001 and then again from
March 2006 to January 2007. From 2014–2016, Tsarfin was"High Times"' director of digital media.
</item 32>

<item 33>
The Education of Shelby Knox
The Education of Shelby Knox is 2005 documentary film that tells the coming-of-age story of public speaker and feminist Shelby Knox, a teenager who joins a
campaign for comprehensive sex education in the high schools of Lubbock, Texas. TEOSK was an official selection of the Sundance Film Festival in 2005 and aired
on PBS’ "P.O.V." series that same year. It was directed and produced by Marion Lipschutz and Rose Rosenblatt.
</item 33>

<item 34>
Pangasinan School of Arts and Trades
Pangasinan School of Arts and Trades, also referred to as PSAT, is a government institution of technical vocation education and training higher learning located
in Alvear Street, Lingayen, Pangasinan, Philippines. PSAT is duly registered by the Technical Education and Skills Development Authority. All PSAT programs are
accredited by the Technical Education and Skills Development Authority (TESDA).
</item 34>

<item 35>
Martha Graham Center of Contemporary Dance
Martha Graham Center of Contemporary Dance is located in New York City and is the headquarters to the Martha Graham School of Contemporary Dance and the Martha
Graham Dance Company, which is the oldest continually performing dance company in the world. The School is focused on teaching Graham's technique; some of its
faculty were trained by Graham herself.
</item 35>

<item 36>
Ella Spira
Ella Spira is a composer based in London, United Kingdom. Spira co-founded the Production Company 'Sisters Grimm', alongside former Royal Ballet ballerina
Pietra Mello-Pittman. Spira writes and composes music for ballet and film, and also works as an arranger making dance remixes for popular UK artists. She was
born in Gloucester, and was mentored by film composer David Arnold.
</item 36>

<item 37>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 37>

<item 38>
Erin Pitt
Pitt was born in Hamilton, Ontario, one of six siblings. She has two sisters and three brothers. She has attended the Hamilton Academy of Performing Arts, where
she studies acting, singing and dancing, and has performed with the Hamilton City Ballet.
</item 38>

<item 39>
Vasant Dhar
Vasant Dhar is a professor at the Stern School of Business and the Center for Data Science at New York University, former Editor-in-Chief of the journal "Big
Data." and the founder of SCT Capital, one of the first machine-learning-based hedge funds in New York City in the 90s.
</item 39>

<item 40>
Yangtze Delta Universities Alliance
Yangtze Delta Universities Alliance is an alliance of eight prestigious universities located in east China. It was established in 2005.
</item 40>

<item 41>
Hephzibah High School
Hephzibah High School is a high school located in south Richmond County in the town of Hephzibah, Georgia, United States. It is the largest high school, by
attendance, in the Richmond County School System. It is located in a rural area and its students generally live in a rural or suburban setting.
</item 41>

<item 42>
Roshni Nadar
Roshni Nadar grew up in Delhi, studied in Vasant Valley School and graduated from Northwestern University majoring in Communication with a focus on
Radio/TV/Film. She also graduated with a Masters in Business Administration having a focus on Social Enterprise Management and Strategy from the Kellogg School
of Management. She worked in various companies as a producer before joining HCL. Within a year of her joining HCL, she was elevated as executive director and
CEO of HCL Corporation.
</item 42>

<item 43>
Friends School Mullica Hill
Friends School Mullica Hill is accredited by the Middle States Association of Colleges and Schools, Commission on Elementary Schools, and is a member of the
National Association of Independent Schools, the Association of Delaware Valley Independent Schools and the New Jersey Association of Independent Schools.
</item 43>

<item 44>
Nuraliza Osman
Nuraliza Osman grew up in Singapore and was a top student and scholar at the [Methodist Girls School] where she won many accolades and excelled academically.
She then attended Victoria Junior College where she studied pre-medicine classes and French. Her studies in French took her to France where she studied briefly
prior to attending university. She is described by her peers as a funny, lovely, independent and determined person who was well-loved. At Methodist Girls School
and Victoria Junior College, she was known for her frank, honest and tomboyish image. Many were surprised at how feminine she became for the Miss Universe
competition.
</item 44>

<item 45>
Boğaziçi University
Boğaziçi University (also known as Bosphorus University, , "Boğaziçi" literally meaning Bosphorus in Turkish) is a major research university located on the
European side of the Bosphorus strait in Istanbul, Turkey. It has four faculties and two schools offering undergraduate degrees, and six institutes offering
graduate degrees. The language of instruction is English.
</item 45>

<item 46>
University of Notre Dame
It also operates facilities in Chicago and Cincinnati for its executive MBA program. Additionally, the Alliance for Catholic Education program offers a Master
of Education program where students study at the university during the summer and teach in Catholic elementary schools, middle schools, and high schools across
the Southern United States for two school years.
</item 46>

<item 47>
TEMSA
TEMSA Global is a coach, bus and light truck manufacturer located in Adana, Turkey. The company is part of the Sabancı Group, a large Turkish industrial and
commercial conglomerate. TEMSA is a member of the Turkish Automotive Manufacturers Association. Temsa's Adana plant has an annual production capacity of 11,500
vehicles; 4,000 buses and coaches and 7,500 light trucks.
</item 47>

<item 48>
Zec Trinité
The ZEC Trinity is a "zone d'exploitation contrôlée" (controlled harvesting zone) (ZEC) in the municipality of the town of Baie-Trinité, in the Manicouagan
Regional County Municipality (RCM), in the administrative region of Côte-Nord (North Shore), in Quebec, in Canada.
</item 48>

<item 49>
Eugene Paul Nassar
Nassar was founder and former Director of the Ethnic Heritage Studies Center at Utica College. His Papers, which include many items—such as notices and reviews
of his work— are housed in the Archives of Utica College.
</item 49>

<item 50>
Jill Bauman
Jill Bauman got her Bachelor of Arts from Adelphi University. She did her Graduate work at Adelphi University and Queens College. She is a Life Member of the
Art Students League of New York.
</item 50>
=== END ITEM id=9150904bfbb37473 ===

=== ITEM id=02eea3eef9763aa1 ===
Gold sentences and facts:
Sentence 0: Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6) and two concertos for two mandolins and orchestra. Wolfgang Amadeus Mozart placed it in his 1787 work Don Giovanni and Beethoven created four variations of it. Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il giovane in 1707 and George Frideric Handel composed Alexander Balus in 1748. Others include Giovani Battista Gervasio (Sonata in D major for Mandolin and Basso Continuo), Giuseppe Giuliano (Sonata in D major for Mandolin and Basso Continuo), Emanuele Barbella (Sonata in D major for Mandolin and Basso Continuo), Domenico Scarlatti (Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo), and Addiego Guerra (Sonata in G major for Mandolin and Basso Continuo).
  Fact 0.0: Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6).
  Fact 0.1: Antonio Vivaldi composed two concertos for two mandolins and orchestra.
  Fact 0.2: Wolfgang Amadeus Mozart placed the mandolin in his 1787 work Don Giovanni.
  Fact 0.3: Beethoven created four variations of the mandolin.
  Fact 0.4: Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il giovane in 1707.
  Fact 0.5: George Frideric Handel composed Alexander Balus in 1748.
  Fact 0.6: Giovani Battista Gervasio composed a Sonata in D major for Mandolin and Basso Continuo.
  Fact 0.7: Giuseppe Giuliano composed a Sonata in D major for Mandolin and Basso Continuo.
  Fact 0.8: Emanuele Barbella composed a Sonata in D major for Mandolin and Basso Continuo.
  Fact 0.9: Domenico Scarlatti composed Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo.
  Fact 0.10: Addiego Guerra composed a Sonata in G major for Mandolin and Basso Continuo.
Sentence 1: The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy. Connecting the sestieri (districts) of San Marco and San Polo, it has been rebuilt several times since its first construction as a pontoon bridge in the 12th century, and is now a significant tourist attraction in the city.
  Fact 1.0: The Rialto Bridge is the oldest of the four bridges spanning the Grand Canal in Venice, Italy.
  Fact 1.1: The Rialto Bridge is called Ponte di Rialto in Italian and Ponte de Rialto in Venetian.
  Fact 1.2: The Rialto Bridge connects the sestieri (districts) of San Marco and San Polo.
  Fact 1.3: The Rialto Bridge has been rebuilt several times since its first construction as a pontoon bridge in the 12th century.
  Fact 1.4: The Rialto Bridge is now a significant tourist attraction in the city of Venice.
Sentence 2: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 2.0: Orlando furioso RV 819 is a three-act opera.
  Fact 2.1: Orlando furioso RV 819 was staged at the Teatro San Angelo, Venice, in 1714.
  Fact 2.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 2.3: Orlando furioso RV 819 is only partly related to Vivaldi's better known Orlando furioso (RV 728) of 1727.
  Fact 2.4: Orlando furioso RV 819 is a recomposition of an 'Orlando furioso' written by Giovanni Alberto Ristori.
  Fact 2.5: Giovanni Alberto Ristori's 'Orlando furioso' was very successfully staged by Vivaldi and his father's 'impresa' in 1713.
  Fact 2.6: The music of Giovanni Alberto Ristori's 'Orlando furioso' survives in a few fragments retained in the score of RV 819.
  Fact 2.7: Vivaldi's first cataloguer, Peter Ryom, did not assign the opera a RV number.
  Fact 2.8: Peter Ryom catalogued the opera as RV Anh. 84.
  Fact 2.9: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.

Retrieved items:
<item 1>
Hochdonn High Bridge
The Hochdonn High Bridge ("Hochbrücke Hochdonn" in German) is a railway bridge in the Marsh Railway crossing the Kiel Canal near Hochdonn, Germany. It is a
riveted steel bridge, "exposed to extreme railway traffic".
</item 1>

<item 2>
Overture in the French style, BWV 831
The Overture in the French style, BWV 831, original title Ouvertüre nach Französischer Art, also known as the French Overture and published as the second half
of Clavier-Übung II in 1735 (paired with the "Italian Concerto"), is a suite in B minor for two-manual harpsichord written by Johann Sebastian Bach. An earlier
version of this work exists, in the key of C minor (BWV 831a); the work was transposed into B minor to complete the cycle of tonalities in Parts One and Two of
the Clavier-Übung. The keys of the six Partitas (B major, C minor, A minor, D major, G major, E minor) form a sequence of intervals going up and then down by
increasing amounts: a second up (B to C), a third down (C to A), a fourth up (A to D), a fifth down (D to G), and finally a sixth up (G to E).
</item 2>

<item 3>
Mass in G major, K. 49
Mozart wrote the Mass in G major at the age of 12. It was however neither his first setting of a part of the mass ordinary — two years earlier he had already
composed a Kyrie (K. 33) —, nor was it his largest composition with a religious theme up to date: his sacred musical play "Die Schuldigkeit des ersten Gebots"
had been premiered in the previous year.
</item 3>

<item 4>
Cello Concerto No. 2 (Haydn)
Joseph Haydn's Concerto No. 2 in D Major for cello and orchestra, Hob. VIIb/2, Op. 101, was composed in 1783 for Antonín Kraft, a cellist of Prince Nikolaus's
Esterházy Orchestra.
</item 4>

<item 5>
Sonata pian' e forte
Sonata pian' e forte was written by Giovanni Gabrieli, an Italian composer and organist in 1597. This is the earliest known piece of music to call for specific
brass instruments.
</item 5>

<item 6>
Artaserse (Vinci)
Artaserse is an opera ("dramma per musica") in three acts composed by Leonardo Vinci to an Italian libretto by Metastasio. This was the first of many musical
settings of arguably Metastasio's most popular libretto, and Vinci and Metastasio were known to have collaborated closely for the world premiere of the opera in
Rome. This was the last opera Vinci composed before his death, and also considered to be his masterpiece, and is known among baroque opera enthusiasts for its
florid vocal lines and taxing tessituras. It premiered during the carnival season on 4 February 1730 at the Teatro delle Dame in Rome. As women were banned from
the opera stage in Rome in the 18th century, all the female roles in the original production were taken up by castrati. However, subsequent 18th-century
productions outside Rome included women in the cast.
</item 6>

<item 7>
Stuart Mitchell
Stuart Mitchell (21 December 1965 – August 2018) was a Scottish pianist and composer, best known for his "Seven Wonders Suite" (2001). "The Seven Wonders Suite"
has been recorded by The Prague Symphony Orchestra conducted by Mario Klemens. A performance of part of the suite was performed in The Dvorak Hall in Prague in
2005. This major symphonic work has placed Mitchell in The Classic FM Hall of Fame since 2005, and is regularly requested by their listeners.
</item 7>

<item 8>
String Quartets, Op. 64 (Haydn)
Joseph Haydn's string quartets, Op. 64 is a set of six string quartets composed in 1790. Along with six earlier quartets published under the opus numbers 54 and
55, they are known as the Tost quartets, after the Hungarian violinist and later merchant Johann Tost who helped Haydn find a publisher for the works. Unlike
the earlier quartets, Haydn actually dedicated the Op. 64 set to Tost in gratitude for his efforts.
</item 8>

<item 9>
Manon Gropius
Alma Manon Gropius (October 5, 1916 – April 22, 1935) was the daughter of the architect Walter Gropius and the composer and diarist Alma Mahler and the
stepdaughter of the novelist and poet Franz Werfel. She is a "Randfigur" (peripheral person) whose importance lies in her key relationships to major figures: a
muse who inspired the composer Alban Berg as well as Werfel and the Nobel Prize-winning writer Elias Canetti. Manon Gropius is most often cited as the "angel"
and dedicatee of Berg's Violin Concerto (1935).
</item 9>

<item 10>
Classical music
Some critics express the opinion that it is only from the mid-19th century, and especially in the 20th century, that the score began to hold such a high
significance. Previously, improvisation (in preludes, cadenzas and ornaments), rhythmic flexibility (e.g., tempo rubato), improvisatory deviation from the score
and oral tradition of playing was integral to the style. Yet in the 20th century, this oral tradition and passing on of stylistic features within classical
music disappeared. Instead, musicians tend to use just the score to play music. Yet, even with the score providing the key elements of the music, there is
considerable controversy about how to perform the works. Some of this controversy relates to the fact that this score-centric approach has led to performances
that emphasize metrically strict block-rhythms (just as the music is notated in the score).
</item 10>

<item 11>
Classical music
The key characteristic of classical music that distinguishes it from popular music and folk music is that the repertoire tends to be written down in musical
notation, creating a musical part or score. This score typically determines details of rhythm, pitch, and, where two or more musicians (whether singers or
instrumentalists) are involved, how the various parts are coordinated. The written quality of the music has enabled a high level of complexity within them: J.S.
Bach's fugues, for instance, achieve a remarkable marriage of boldly distinctive melodic lines weaving in counterpoint yet creating a coherent harmonic logic
that would be impossible in the heat of live improvisation. The use of written notation also preserves a record of the works and enables Classical musicians to
perform music from many centuries ago. Musical notation enables 2000s-era performers to sing a choral work from the 1300s Renaissance era or a 1700s Baroque
concerto with many of the features of the music (the melodies, lyrics, forms, and rhythms) being reproduced.
</item 11>

<item 12>
Delaware Memorial Bridge
The Delaware Memorial Bridge is a twin suspension bridge crossing the Delaware River. The toll bridges carry Interstate 295 and U.S. Route 40 between Delaware
and New Jersey. The bridge was designed by the firm known today as HNTB with consulting help from engineer Othmar Ammann, whose other designs include the Walt
Whitman Bridge (which is similar in appearance, except for the fact that it is a single span) and Verrazzano-Narrows Bridge. It is also one of only two
crossings of the Delaware River with both U.S. Highway and Interstate Highway designations, the other being the Benjamin Franklin Bridge.
</item 12>

<item 13>
Cincinnati Southern Bridge
The Cincinnati Southern Bridge, officially the Cincinnati Southern Railroad Swinging Truss Bridge, is a swing bridge that carries the Norfolk Southern Railway
over the Ohio River between Cincinnati, Ohio and Ludlow, Kentucky in the United States. The bridge is composed of four through truss spans: a main span on the
northern side of the bridge, a currently unused swing span on the southern side, and two additional spans over the main shipping channels in the center of the
bridge. The bridge crosses the Ohio River just downstream from downtown Cincinnati, and can be seen clearly from the lower level of the nearby Brent Spence
Bridge.
</item 13>

<item 14>
Konrad Adenauer Bridge
The Konrad Adenauer Bridge (in German: Konrad-Adenauer-Brücke) is one of two road bridges crossing the Rhine between the German cities of Mannheim and
Ludwigshafen am Rhein. The other bridge is the Kurt Schumacher Bridge.
</item 14>

<item 15>
Frédéric Chopin
Chopin's qualities as a pianist and composer were recognized by many of his fellow musicians. Schumann named a piece for him in his suite Carnaval, and Chopin
later dedicated his Ballade No. 2 in F major to Schumann. Elements of Chopin's music can be traced in many of Liszt's later works. Liszt later transcribed for
piano six of Chopin's Polish songs. A less fraught friendship was with Alkan, with whom he discussed elements of folk music, and who was deeply affected by
Chopin's death.
</item 15>

<item 16>
Classical music
Classical music has often incorporated elements or material from popular music of the composer's time. Examples include occasional music such as Brahms' use of
student drinking songs in his Academic Festival Overture, genres exemplified by Kurt Weill's The Threepenny Opera, and the influence of jazz on early- and
mid-20th-century composers including Maurice Ravel, exemplified by the movement entitled "Blues" in his sonata for violin and piano. Certain postmodern,
minimalist and postminimalist classical composers acknowledge a debt to popular music.
</item 16>

<item 17>
Adolf Fredrik Lindblad
Adolf Fredrik Lindblad (1 February 1801, Skänninge – 23 August 1878, Linköping) was a Swedish composer from the Romantic era. He is mostly known for his
compositions of Swedish song or "lieder", of which he produced over 200. His other well-known compositions include his "Symphony No. 1 in C major", "Symphony
No. 2 in D major", and an opera titled "Frondörerna" ("The Rebels"). He was a well-respected friend of Felix Mendelssohn, and had a collaborative relationship
with the famous Swedish soprano, Jenny Lind.
</item 17>

<item 18>
Giovanni Cifolelli
Giovanni Cifolelli was an Italian mandolin virtuoso and dramatic composer whose date and place of birth are unknown. In 1764 he made his appearance in Paris as
a mandolin virtuoso and was highly esteemed, both as a performer and teacher. He published his "Method for the mandolin" while residing in Paris, which met with
great success throughout France, being the most popular of its period.
</item 18>

<item 19>
Mitzi Meyerson
She was born into a musical family in Chicago, Illinois, where she began her concert career at the age of seven. After completing her university and graduate
studies in Chicago and Oberlin, Ohio, she moved to London to co-found the ensemble Trio Sonnerie (with Monica Huggett and Sarah Cunningham), with whom she
performed and recorded extensively.
</item 19>

<item 20>
Johann Grabbe
A child prodigy, he became a member of the Bückeburg Court choir at 11, learned the organ from Cornelius Conradus, succeeded him as organist, and was then, like
Heinrich Schütz, awarded a scholarship to study with Giovanni Gabrieli in Venice. While there, Grabbe published his "Primo libro" of madrigals as his graduation
thesis.
</item 20>

<item 21>
Chromatic Fantasia and Fugue
The Chromatic Fantasia and Fugue in D minor, , is a work for harpsichord by Johann Sebastian Bach. Bach probably composed it during his time in Köthen from 1717
to 1723. The piece was already regarded as a unique masterpiece during his lifetime. It is now often played on piano.
</item 21>

<item 22>
Death of a Composer
The Death of a Composer is a series of ten opera libretti by Peter Greenaway dealing with the deaths of ten 20th-century composers from Anton Webern to John
Lennon. All ten composers left behind ten common clues related to their deaths. Greenaway was interested in this commonality and explored this in the operas,
each written or to be written by a different composer. Louis Andriessen finished "Rosa - A Horse Drama" in 1995. Geoffrey Fallthius is a fictional character
from Greenaway's "The Falls", a pupil of Tulse Luper. Indeed, aside from Webern and Lennon, all of the composers are fictitious.
</item 22>

<item 23>
Bridge of Sighs
The Bridge of Sighs (Italian: Ponte dei Sospiri) is a bridge located in Venice, northern Italy. The enclosed bridge is made of white limestone, has windows with
stone bars, passes over the Rio di Palazzo, and connects the New Prison (Prigioni Nuove) to the interrogation rooms in the Doge's Palace. It was designed by
Antonio Contino (whose uncle Antonio da Ponte had designed the Rialto Bridge) and was built in 1600.
</item 23>

<item 24>
Overture in the French style, BWV 831
The key sequence continues into "Clavier-Übung II" (1735) with two larger works: the Italian Concerto, a seventh down (E to F), and the French Overture, an
augmented fourth up (F to B). Thus this sequence of customary tonalities for 18th-century keyboard compositions is complete, extending from the first letter of
his name (Bach's "home" key, B, in German is B) to the last letter of his name (B in German is H).
</item 24>

<item 25>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 25>

<item 26>
Frédéric Chopin
The two mature piano sonatas (No. 2, Op. 35, written in 1839 and No. 3, Op. 58, written in 1844) are in four movements. In Op. 35, Chopin was able to combine
within a formal large musical structure many elements of his virtuosic piano technique—"a kind of dialogue between the public pianism of the brilliant style and
the German sonata principle". The last movement, a brief (75-bar) perpetuum mobile in which the hands play in unmodified octave unison throughout, was found
shocking and unmusical by contemporaries, including Schumann. The Op. 58 sonata is closer to the German tradition, including many passages of complex
counterpoint, "worthy of Brahms" according to the music historians Kornel Michałowski and Jim Samson.
</item 26>

<item 27>
Classical music
It is in this time that the notation of music on a staff and other elements of musical notation began to take shape. This invention made possible the separation
of the composition of a piece of music from its transmission; without written music, transmission was oral, and subject to change every time it was transmitted.
With a musical score, a work of music could be performed without the composer's presence. The invention of the movable-type printing press in the 15th century
had far-reaching consequences on the preservation and transmission of music.
</item 27>

<item 28>
Paris
Romantic-era composers (in Paris) include Hector Berlioz (La Symphonie fantastique), Charles Gounod (Faust), Camille Saint-Saëns (Samson et Delilah), Léo
Delibes (Lakmé) and Jules Massenet (Thaïs), among others. Georges Bizet's Carmen premiered 3 March 1875. Carmen has since become one of the most popular and
frequently-performed operas in the classical canon; Impressionist composers Claude Debussy ((La Mer) and Maurice Ravel (Boléro) also made significant
contributions to piano (Clair de lune, Miroirs), orchestra, opera (Palléas et Mélisande), and other musical forms. Foreign-born composers have made their homes
in Paris and have made significant contributions both with their works and their influence. They include Frédéric Chopin (Poland), Franz Liszt (Hungary),
Jacques Offenbach (Germany), and Igor Stravinsky (Russia).
</item 28>

<item 29>
Violin Concerto (Nielsen)
Carl Nielsen's Concerto for Violin and orchestra, op. 33 [D.F.61] was written for Hungarian violinist Dr. Emil Telmányi, Nielsen's son-in-law, in 1911. The
concerto has three movements , including a slow prelude.
</item 29>

<item 30>
Clarinet Concerto No. 2 (Weber)
Carl Maria von Weber wrote his Clarinet Concerto No. 2 in E major, Op. 74, J. 118 in 1811, and premiered on December 25, 1813. It is composed of three
movements:
</item 30>

<item 31>
Mandolin
Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6) and two concertos for two mandolins and orchestra. Wolfgang Amadeus Mozart placed it
in his 1787 work Don Giovanni and Beethoven created four variations of it. Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il
giovane in 1707 and George Frideric Handel composed Alexander Balus in 1748. Others include Giovani Battista Gervasio (Sonata in D major for Mandolin and Basso
Continuo), Giuseppe Giuliano (Sonata in D major for Mandolin and Basso Continuo), Emanuele Barbella (Sonata in D major for Mandolin and Basso Continuo),
Domenico Scarlatti (Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo), and Addiego Guerra (Sonata in G major for Mandolin and Basso Continuo).
</item 31>

<item 32>
Molitor Stradivarius
The Molitor Stradivarius is an antique violin made by Italian luthier Antonio Stradivari of Cremona in 1697, the very beginning of the maker's celebrated
"Golden" period. It bears the label "Antonius Stradivarius Cremonensis / Faciebat Anno 1697" and is branded to the lower rib, "Curtis Phila."
</item 32>

<item 33>
Royal Albert Bridge
The Royal Albert Bridge was designed by Isambard Kingdom Brunel. Surveying started in 1848 and construction commenced in 1854. The first main span was
positioned in 1857 and the completed bridge was opened by Prince Albert on 2 May 1859. Brunel died later that year and his name was then placed above the
portals at either end of the bridge as a memorial. Work was carried out during the twentieth century to replace the approach spans and strengthen the main
spans. It has attracted sightseers since its construction and has appeared in many paintings, photographs, guidebooks, postage stamps and on the UK £2 coin.
Anniversary celebrations took place in 1959 and 2009.
</item 33>

<item 34>
C (musical note)
Middle C (the fourth C key from left on a standard 88 - key piano keyboard) is designated C in scientific pitch notation, the most commonly recognized in
auditory science, while both C and the Helmholtz designation c 'are used in musical studies. Other note - octave systems, including those used by some makers of
digital music keyboards, may refer to Middle C differently. In MIDI, Middle C is note number 60.
</item 34>

<item 35>
Hammer Stradivarius
The Hammer Stradivarius is an antique violin made by Italian luthier Antonio Stradivari (1644–1737) of Cremona. The back measures 36 cm, bearing the label
inside: ""Antonius Stradivarius Cremonensis/Faciebat Anno 1707"". Dating from 1707, it was made during Stradivari's 'golden' period.
</item 35>

<item 36>
Violin Concerto (Mendelssohn)
Felix Mendelssohn's Violin Concerto in E minor, Op. 64, is his last large orchestral work. It forms an important part of the violin repertoire and is one of the
most popular and most frequently performed violin concertos in history. A typical performance lasts just under half an hour.
</item 36>

<item 37>
Piano Sonata in A minor, D 784 (Schubert)
Franz Schubert's Piano Sonata in A minor, D 784 (posthumously published as Op. 143), is one of Schubert's major compositions for the piano. Schubert composed
the work in February 1823, perhaps as a response to his illness the year before. It was however not published until 1839, eleven years after his death. It was
given the opus number 143 and a dedication to Felix Mendelssohn by its publishers. The D 784 sonata, Schubert's last to be in three movements, is seen by many
to herald a new era in Schubert's output for the piano, and to be a profound and sometimes almost obsessively tragic work.
</item 37>

<item 38>
Rialto Bridge
The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy. Connecting
the sestieri (districts) of San Marco and San Polo, it has been rebuilt several times since its first construction as a pontoon bridge in the 12th century, and
is now a significant tourist attraction in the city.
</item 38>

<item 39>
Frédéric Chopin
At the funeral of the tenor Adolphe Nourrit in Paris in 1839, Chopin made a rare appearance at the organ, playing a transcription of Franz Schubert's lied Die
Gestirne. On 26 July 1840 Chopin and Sand were present at the dress rehearsal of Berlioz's Grande symphonie funèbre et triomphale, composed to commemorate the
tenth anniversary of the July Revolution. Chopin was reportedly unimpressed with the composition.
</item 39>

<item 40>
Antonio Vivaldi
Antonio Lucio Vivaldi (Italian: (anˈtɔːnjo ˈluːtʃo viˈvaldi); 4 March 1678 -- 28 July 1741) was an Italian Baroque musical composer, virtuoso violinist,
teacher, and cleric. Born in Venice, he is recognized as one of the greatest Baroque composers, and his influence during his lifetime was widespread across
Europe. He composed many instrumental concertos, for the violin and a variety of other instruments, as well as sacred choral works and more than forty operas.
His best - known work is a series of violin concertos known as the Four Seasons.
</item 40>

<item 41>
Flute sonata in E minor (HWV 379)
The Flute sonata in E minor (HWV 379) was composed (circa 1727-28) by George Frideric Handel for flute and keyboard (harpsichord). The work is also referred to
as "Opus 1 No. 1a", and was first published in 1879 by Chrysander. Other catalogues of Handel's music have referred to the work as HG xxvii,2; and HHA iv/3,2.
</item 41>

<item 42>
Assut de l'Or Bridge
The Assut de l'Or Bridge (Valencian: "Pont de l'Assut de l'Or", Spanish: "Puente de la Presa del Oro") is a white single-pylon cable-stayed bridge in Valencia,
Spain designed by Valencian architect and civil engineer Santiago Calatrava and completed in December 2008. The name "l'Assut de l'Or" is Valencian for "the Dam
of the Gold" and refers to a dam that was located nearby, although locally it is referred to as "El Jamonero" (The Ham Holder) or "Pont de l'Arpa", Spanish:
"Puente del Arpa" (The Harp Bridge). Calatrava called it the Serreria Bridge.
</item 42>

<item 43>
Ducharme Bridge
The Ducharme Bridge (French: "Pont Ducharme") is a covered bridge with a lattice truss structure, which crosses the Bostonnais River in the center of La
Bostonnais, Quebec. The bridge was built in 1946 and it is long. It was classified as a historic monument in 2006, because it was a late example of an
elaborated town bridge, a truss developed by the Departement of colonization of Quebec at the turn of the 20th century. It was named after Romulus Ducharme, MLA
of Laviolette in 1936-1939 and 1944-1966.
</item 43>

<item 44>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 44>

<item 45>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 45>

<item 46>
Peter Winter
Peter Winter (baptized 28 August 1754 – 17 October 1825) was a German opera composer who followed Mozart and preceded Weber, acting as a bridge between the two
in the development of German opera. (His name is sometimes given as Peter von Winter.)
</item 46>

<item 47>
Francis Scott Key Bridge (Baltimore)
The Francis Scott Key Bridge, also known as the Outer Harbor Bridge or simply the Key Bridge, is a steel arch-shaped continuous through truss bridge spanning
the Patapsco River in Baltimore, Maryland, USA. The main span of is the third longest span of any continuous truss in the world. It is also the longest bridge
in the Baltimore area.
</item 47>

<item 48>
Cardillac
Cardillac is an opera by Paul Hindemith in three acts and four scenes. Ferdinand Lion wrote the libretto based on characters from the short story "Das Fräulein
von Scuderi" by E.T.A. Hoffmann.
</item 48>

<item 49>
Pezzo capriccioso
Pyotr Ilyich Tchaikovsky composed his Pezzo capriccioso, Op. 62, for cello and orchestra in a single week in August 1887. Belying its title, this work is
written in the somber key of B minor, the same key as the Symphony No. 6 "Pathétique". The "Pezzo" is not capricious in a lighthearted sense. The "capriccioso"
aspect comes from Tchaikovsky's fanciful treatment of various aspects of the work's simple theme. Despite some rapid passages and a turn to the major key,
Tchaikovsky preserves the basic pulse and sober mood throughout the piece.
</item 49>

<item 50>
Frédéric Chopin
In September 1828 Chopin, while still a student, visited Berlin with a family friend, zoologist Feliks Jarocki, enjoying operas directed by Gaspare Spontini and
attending concerts by Carl Friedrich Zelter, Felix Mendelssohn and other celebrities. On an 1829 return trip to Berlin, he was a guest of Prince Antoni
Radziwiłł, governor of the Grand Duchy of Posen—himself an accomplished composer and aspiring cellist. For the prince and his pianist daughter Wanda, he
composed his Introduction and Polonaise brillante in C major for cello and piano, Op. 3.
</item 50>
=== END ITEM id=02eea3eef9763aa1 ===

=== ITEM id=eb7fc3c285d64c4e ===
Gold sentences and facts:
Sentence 0: Ashkenazi Jews represent the bulk of modern Jewry, with at least 70% of Jews worldwide (and up to 90% prior to World War II and the Holocaust). As a result of their emigration from Europe, Ashkenazim also represent the overwhelming majority of Jews in the New World continents, in countries such as the United States, Canada, Argentina, Australia, and Brazil. In France, the immigration of Jews from Algeria (Sephardim) has led them to outnumber the Ashkenazim. Only in Israel is the Jewish population representative of all groups, a melting pot independent of each group's proportion within the overall world Jewish population.
  Fact 0.0: Ashkenazi Jews represent the bulk of modern Jewry.
  Fact 0.1: Ashkenazi Jews represent at least 70% of Jews worldwide.
  Fact 0.2: Ashkenazi Jews represented up to 90% of Jews worldwide prior to World War II and the Holocaust.
  Fact 0.3: Ashkenazim represent the overwhelming majority of Jews in the New World continents as a result of their emigration from Europe.
  Fact 0.4: Ashkenazim represent the overwhelming majority of Jews in the United States, Canada, Argentina, Australia, and Brazil.
  Fact 0.5: In France, the immigration of Jews from Algeria (Sephardim) has led them to outnumber the Ashkenazim.
  Fact 0.6: Only in Israel is the Jewish population representative of all groups.
  Fact 0.7: Israel's Jewish population is a melting pot independent of each group's proportion within the overall world Jewish population.
Sentence 1: A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated "Two major groups were identified by principal component, phylogenetic, and identity by descent (IBD) analysis: Middle Eastern Jews and European/Syrian Jews. The IBD segment sharing and the proximity of European Jews to each other and to southern European populations suggested similar origins for European Jewry and refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to the formation of Ashkenazi Jewry", as both groups – the Middle Eastern Jews and European/Syrian Jews – shared common ancestors in the Middle East about 2500 years ago. The study examines genetic markers spread across the entire genome and shows that the Jewish groups (Ashkenazi and non Ashkenazi) share large swaths of DNA, indicating close relationships and that each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its own genetic signature but is more closely related to the other Jewish groups than to their fellow non-Jewish countrymen. Atzmon's team found that the SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than non-Jews. Results of the analysis also tally with biblical accounts of the fate of the Jews. The study also found that with respect to non-Jewish European groups, the population most closely related to Ashkenazi Jews are modern-day Italians. The study speculated that the genetic-similarity between Ashkenazi Jews and Italians may be due to inter-marriage and conversions in the time of the Roman Empire. It was also found that any two Ashkenazi Jewish participants in the study shared about as much DNA as fourth or fifth cousins.
  Fact 1.0: A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated that two major groups were identified by principal component, phylogenetic, and identity by descent (IBD) analysis: Middle Eastern Jews and European/Syrian Jews.
  Fact 1.1: The study stated that the IBD segment sharing and the proximity of European Jews to each other and to southern European populations suggested similar origins for European Jewry.
  Fact 1.2: The study stated that the IBD analysis refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to the formation of Ashkenazi Jewry.
  Fact 1.3: The study stated that Middle Eastern Jews and European/Syrian Jews shared common ancestors in the Middle East about 2500 years ago.
  Fact 1.4: The study examines genetic markers spread across the entire genome.
  Fact 1.5: The study shows that the Jewish groups (Ashkenazi and non-Ashkenazi) share large swaths of DNA, indicating close relationships.
  Fact 1.6: Each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its own genetic signature.
  Fact 1.7: Each of the Jewish groups in the study is more closely related to the other Jewish groups than to its fellow non-Jewish countrymen.
  Fact 1.8: The study found that SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than non-Jews.
  Fact 1.9: Results of the analysis tally with biblical accounts of the fate of the Jews.
  Fact 1.10: With respect to non-Jewish European groups, the population most closely related to Ashkenazi Jews is modern-day Italians.
  Fact 1.11: The study speculated that the genetic similarity between Ashkenazi Jews and Italians may be due to inter-marriage and conversions in the time of the Roman Empire.
  Fact 1.12: Any two Ashkenazi Jewish participants in the study shared about as much DNA as fourth or fifth cousins.

Retrieved items:
<item 1>
Ashkenazi Jews
The genome-wide genetic study carried out in 2010 by Behar et al. examined the genetic relationships among all major Jewish groups, including Ashkenazim, as
well as the genetic relationship between these Jewish groups and non-Jewish ethnic populations. The study found that contemporary Jews (excluding Indian and
Ethiopian Jews) have a close genetic relationship with people from the Levant. The authors explained that "the most parsimonious explanation for these
observations is a common genetic origin, which is consistent with an historical formulation of the Jewish people as descending from ancient Hebrew and Israelite
residents of the Levant".
</item 1>

<item 2>
Jews
Subsequent studies carried out by Feder et al. confirmed the large portion of non-local maternal origin among Ashkenazi Jews. Reflecting on their findings
related to the maternal origin of Ashkenazi Jews, the authors conclude "Clearly, the differences between Jews and non-Jews are far larger than those observed
among the Jewish communities. Hence, differences between the Jewish communities can be overlooked when non-Jews are included in the comparisons."
</item 2>

<item 3>
Ashkenazi Jews
A 2006 study found Ashkenazi Jews to be a clear, homogeneous genetic subgroup. Strikingly, regardless of the place of origin, Ashkenazi Jews can be grouped in
the same genetic cohort – that is, regardless of whether an Ashkenazi Jew's ancestors came from Poland, Russia, Hungary, Lithuania, or any other place with a
historical Jewish population, they belong to the same ethnic group. The research demonstrates the endogamy of the Jewish population in Europe and lends further
credence to the idea of Ashkenazi Jews as an ethnic group. Moreover, though intermarriage among Jews of Ashkenazi descent has become increasingly common, many
Haredi Jews, particularly members of Hasidic or Hareidi sects, continue to marry exclusively fellow Ashkenazi Jews. This trend keeps Ashkenazi genes prevalent
and also helps researchers further study the genes of Ashkenazi Jews with relative ease. It is noteworthy that these Haredi Jews often have extremely large
families.
</item 3>

<item 4>
Ashkenazi Jews
Atzmon's team found that the SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than
non-Jews. Results of the analysis also tally with biblical accounts of the fate of the Jews. The study also found that with respect to non-Jewish European
groups, the population most closely related to Ashkenazi Jews are modern-day Italians. The study speculated that the genetic-similarity between Ashkenazi Jews
and Italians may be due to inter-marriage and conversions in the time of the Roman Empire. It was also found that any two Ashkenazi Jewish participants in the
study shared about as much DNA as fourth or fifth cousins.
</item 4>

<item 5>
Ashkenazi Jews
A 2001 study by Nebel et al. showed that both Ashkenazi and Sephardic Jewish populations share the same overall paternal Near Eastern ancestries. In comparison
with data available from other relevant populations in the region, Jews were found to be more closely related to groups in the north of the Fertile Crescent.
The authors also report on Eu 19 (R1a) chromosomes, which are very frequent in Central and Eastern Europeans (54%–60%) at elevated frequency (12.7%) in
Ashkenazi Jews. They hypothesized that the differences among Ashkenazim Jews could reflect low-level gene flow from surrounding European populations and/or
genetic drift during isolation. A later 2005 study by Nebel et al., found a similar level of 11.5% of male Ashkenazim belonging to R1a1a (M17+), the dominant
Y-chromosome haplogroup in Central and Eastern Europeans.
</item 5>

<item 6>
Ashkenazi Jews
It is estimated that in the 11th century Ashkenazi Jews composed only three percent of the world's Jewish population, while at their peak in 1931 they accounted
for 92 percent of the world's Jews. Immediately prior to the Holocaust, the number of Jews in the world stood at approximately 16.7 million. Statistical figures
vary for the contemporary demography of Ashkenazi Jews, oscillating between 10 million and 11.2 million. Sergio DellaPergola in a rough calculation of Sephardic
and Mizrahi Jews, implies that Ashkenazi make up less than 74% of Jews worldwide. Other estimates place Ashkenazi Jews as making up about 75% of Jews worldwide.
</item 6>

<item 7>
Ashkenazi Jews
A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated "Two major groups were identified by principal component, phylogenetic, and identity by descent
(IBD) analysis: Middle Eastern Jews and European/Syrian Jews. The IBD segment sharing and the proximity of European Jews to each other and to southern European
populations suggested similar origins for European Jewry and refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to
the formation of Ashkenazi Jewry", as both groups – the Middle Eastern Jews and European/Syrian Jews – shared common ancestors in the Middle East about 2500
years ago. The study examines genetic markers spread across the entire genome and shows that the Jewish groups (Ashkenazi and non Ashkenazi) share large swaths
of DNA, indicating close relationships and that each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its
own genetic signature but is more closely related to the other Jewish groups than to their fellow non-Jewish countrymen.
</item 7>

<item 8>
Ashkenazi Jews
A 2010 study by Bray et al., using SNP microarray techniques and linkage analysis found that when assuming Druze and Palestinian Arab populations to represent
the reference to world Jewry ancestor genome, between 35 to 55 percent of the modern Ashkenazi genome can possibly be of European origin, and that European
"admixture is considerably higher than previous estimates by studies that used the Y chromosome" with this reference point. Assuming this reference point the
linkage disequilibrium in the Ashkenazi Jewish population was interpreted as "matches signs of interbreeding or 'admixture' between Middle Eastern and European
populations". On the Bray et al. tree, Ashkenazi Jews were found to be a genetically more divergent population than Russians, Orcadians, French, Basques,
Italians, Sardinians and Tuscans. The study also observed that Ashkenazim are more diverse than their Middle Eastern relatives, which was counterintuitive
because Ashkenazim are supposed to be a subset, not a superset, of their assumed geographical source population. Bray et al.
</item 8>

<item 9>
Jews
Ashkenazi Jews represent the bulk of modern Jewry, with at least 70% of Jews worldwide (and up to 90% prior to World War II and the Holocaust). As a result of
their emigration from Europe, Ashkenazim also represent the overwhelming majority of Jews in the New World continents, in countries such as the United States,
Canada, Argentina, Australia, and Brazil. In France, the immigration of Jews from Algeria (Sephardim) has led them to outnumber the Ashkenazim. Only in Israel
is the Jewish population representative of all groups, a melting pot independent of each group's proportion within the overall world Jewish population.
</item 9>

<item 10>
Ashkenazi Jews
In an ethnic sense, an Ashkenazi Jew is one whose ancestry can be traced to the Jews who settled in Central Europe. For roughly a thousand years, the Ashkenazim
were a reproductively isolated population in Europe, despite living in many countries, with little inflow or outflow from migration, conversion, or
intermarriage with other groups, including other Jews. Human geneticists have argued that genetic variations have been identified that show high frequencies
among Ashkenazi Jews, but not in the general European population, be they for patrilineal markers (Y-chromosome haplotypes) and for matrilineal markers
(mitotypes). However, a 2013 study of Ashkenazi mitochondrial DNA, from the University of Huddersfield in England, suggests that at least 80 percent of the
Ashkenazi maternal lineages derive from the assimilation of mtDNAs indigenous to Europe, probably as a consequence of conversion. Since the middle of the 20th
century, many Ashkenazi Jews have intermarried, both with members of other Jewish communities and with people of other nations and faiths.
</item 10>
=== END ITEM id=eb7fc3c285d64c4e ===

=== ITEM id=1d9f214b115984cb ===
Gold sentences and facts:
Sentence 0: Notus is a small rural city in Canyon County, Idaho, United States. The population was 531 at the 2010 census and is the smallest town out of the eight in Canyon County. It is part of the Boise City–Nampa, Idaho Metropolitan Statistical Area.
  Fact 0.0: Notus is a small rural city in Canyon County, Idaho, United States.
  Fact 0.1: Notus had a population of 531 at the 2010 census.
  Fact 0.2: Notus is the smallest town out of the eight in Canyon County.
  Fact 0.3: Notus is part of the Boise City–Nampa, Idaho Metropolitan Statistical Area.
Sentence 1: KTRP (1450 AM) is a radio station licensed to serve the community of Notus, Idaho, United States. The station is owned by Centro Familiar Cristiano. KTRP is silent .
  Fact 1.0: KTRP (1450 AM) is a radio station licensed to serve the community of Notus, Idaho, United States.
  Fact 1.1: KTRP is owned by Centro Familiar Cristiano.
  Fact 1.2: KTRP is silent.

Retrieved items:
<item 1>
KRQQ
KRQQ is an FM radio station in Tucson, Arizona, which is licensed to broadcast on the frequency of 93.7 MHz. It has a power of 93,000 watts effective radiated
power and is owned by . Its transmitter is on Tucson Mountain. Known as 93.7 KRQ, the station plays Top 40 (CHR) music, and its primary audience or demographic
is teens and young adults. Its studios are located north of downtown Tucson along Oracle Road.
</item 1>

<item 2>
KFRU
KFRU (1400 AM) is a radio station located in Columbia, Missouri, broadcasting with 1 kW of power. Its programming format consists primarily of news, talk and
sports. The station is licensed to Cumulus Media.
</item 2>

<item 3>
CKRD-FM
Owned by Touch Canada Broadcasting (2006) Inc. (the general partner) and 1188011 Alberta Ltd. and Touch Canada Broadcasting Inc. (the limited partners),
carrying on business as Touch Canada Broadcasting Limited Partnership, the station received Canadian Radio-television and Telecommunications Commission on
December 8, 2009.
</item 3>

<item 4>
KTRP (AM)
KTRP (1450 AM) is a radio station licensed to serve the community of Notus, Idaho, United States. The station is owned by Centro Familiar Cristiano. KTRP is
silent .
</item 4>

<item 5>
Tucson, Arizona
The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of
the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are:
KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University
of Arizona (as is sister station KUAS 27).
</item 5>

<item 6>
WKTK
WKTK is a commercial radio station licensed in Crystal River, Florida, broadcasting to the Gainesville–Ocala, Florida area on 98.5 FM.
</item 6>

<item 7>
KYSE
KYSE is a Regional Mexican radio station at 94.7 FM in El Paso, Texas, airing the "La Tricolor " format from its owner, Entravision Communications. The station
has been an Alternative Rock station KHRO (Hero 94.7) and Country stations KATM and KSET. Its studio facilities are located on North Mesa Street/Highway 20 in
northwest El Paso, and its transmitter is located atop the Franklin Mountains in the El Paso city limits.
</item 7>

<item 8>
KRSU (FM)
KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota. The station is owned by Minnesota Public Radio (MPR), and airs MPR's "Classical Music
Network", originating from KSJN in Minneapolis/St. Paul.
</item 8>

<item 9>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 9>

<item 10>
KPBD
KPBD (89.3 FM) is a defunct American non-commercial educational radio station that was licensed to serve the community of Big Spring, the county seat of Howard
County, Texas. The station's broadcast license was held by Paulino Bernal Evangelism. The station began broadcasting in June 2005 and went dark in May 2009
which led to the cancellation of the station's broadcast license in June 2011.
</item 10>
=== END ITEM id=1d9f214b115984cb ===
