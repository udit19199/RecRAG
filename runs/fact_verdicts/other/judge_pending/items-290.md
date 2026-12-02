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

=== ITEM id=fb6eafd57ba99c68 ===
Gold sentences and facts:
Sentence 0:  He creates bespoke millinery under the J Smith Esquire brand for a portfolio of private clients that includes Angelina Jolie, Brad Pitt and Amal Clooney.
  Fact 0.0: This person creates bespoke millinery under the J Smith Esquire brand.
  Fact 0.1: This person creates bespoke millinery for a portfolio of private clients.
  Fact 0.2: The portfolio of private clients includes Angelina Jolie.
  Fact 0.3: The portfolio of private clients includes Brad Pitt.
  Fact 0.4: The portfolio of private clients includes Amal Clooney.
Sentence 1: Amal Clooney ("née" Alamuddin, Arabic: أمل علم الدين‎ ‎ ; born 3 February 1978) is a barrister at Doughty Street Chambers, specialising in international law and human rights.
  Fact 1.0: Amal Clooney is also known by the name Alamuddin (née Alamuddin).
  Fact 1.1: Amal Clooney's Arabic name is أمل علم الدين.
  Fact 1.2: Amal Clooney was born on 3 February 1978.
  Fact 1.3: Amal Clooney is a barrister at Doughty Street Chambers.
  Fact 1.4: Amal Clooney specialises in international law.
  Fact 1.5: Amal Clooney specialises in human rights.

Retrieved items:
<item 1>
Katherine Dienes
Katherine Dienes (born 1970) is a New Zealand-born organist, conductor and composer.

 She is currently Organist and Master of the Choristers at Guildford Cathedral and is the first woman to hold the most senior musical post in a Church of
England cathedral.

 Her husband is Patrick Williams - librarian of the Royal Phillharmonic Orchestra, and they have a daughter, Hannah, who is currently a chorister at Guildford
Cathedral
</item 1>

<item 2>
Mark Benton
Mark Benton (born 16 November 1965) is an English actor, known for his roles as Eddie in "Early Doors", Howard in "Northern Lights" and Martin Pond in
"Barbara".

 Benton has also starred in BBC One drama, "Waterloo Road" as maths teacher, Daniel Chalk from 2011 to 2013 and again in 2014.
</item 2>

<item 3>
David Finnegan
David Ignatius Finnegan (January 28, 1941 – October 12, 2015) was an American attorney, talk show host, and politician.

 He was a partner at Finnegan, Underwood, Ryan & Tierney.
</item 3>

<item 4>
Amal Clooney
Amal Clooney ("née" Alamuddin, Arabic: أمل علم الدين‎ ‎ ; born 3 February 1978) is a barrister at Doughty Street Chambers, specialising in international law and
human rights.

 Her clients include Julian Assange, the founder of WikiLeaks, in his fight against extradition.

 She has also represented the former prime minister of Ukraine, Yulia Tymoshenko, and Egyptian-Canadian journalist Mohamed Fahmy.

 She is married to the American actor George Clooney.
</item 4>

<item 5>
Barbados Bar Association
The Barbados Bar Association is a voluntary association of attorneys in Barbados who practise at the independent bar as barristers and Queen's Counsel.

 It was created by the Barbados Bar Association Act of 1940.
</item 5>

<item 6>
Shahram Taghavi
Shahram Taghavi is a barrister practising in the United Kingdom.

 He is a specialist in Judicial Review, Human Rights, Immigration and EU law.

 He was called to the England & Wales bar in 1994.

 He is a partner at Article 1, a law firm specialising in immigration, EU freedoms of movement and human rights law.

 He practised as an independent barrister at Doughty Street Chambers specialising in immigration and public law.

 He was head of both the Immigration and Public Law departments at Simons Muirhead & Burton solicitors.

 He was a Senior Barrister at Bates Wells & Braithwaite LLP as a member of their Public & Regulatory and Immigration departments, Deputy Head of Immigration at
Lewis Silkin LLP, Head of Immigration at Charles Russell LLP (now Charles Russell Speechly LLP) and National Head of Immigration at Grant Thornton LLP.
</item 6>

<item 7>
Baron Plunket
Baron Plunket, of Newtown in the County of Cork, is a title in the Peerage of the United Kingdom.

 It was created in 1827 for the prominent Irish lawyer and Whig politician William Plunket.

 He served as Lord Chancellor of Ireland from 1830 and 1834 and again from 1835 to 1841.

 His eldest son, the second Baron, was Bishop of Tuam, Killala and Achonry between 1839 and 1866.

 He was succeeded by his younger brother, the third Baron.

 He was a barrister.

 His eldest son, the fourth Baron, served as Archbishop of Dublin between 1884 and 1897.

 He was succeeded by his eldest son, the fifth Baron.

 He was a diplomat and held office as Governor of New Zealand between 1904 and 1910.

 His grandson, Patrick, the seventh Baron, was Equerry to both King George VI and Queen Elizabeth II.

 He was succeeded by his younger brother, Robin who died in 2013 and was in turn succeeded by his nephew, Tyrone who was a Page of Honour to Queen Elizabeth II.
</item 7>

<item 8>
Edward Fitzgerald (barrister)
Edward Hamilton Fitzgerald CBE QC is an English barrister who specialises in criminal law, public law, and international human rights law.

 His work against the death penalty has led him to represent despised criminals such as: Myra Hindley, a perpetrator in the Moors murders; Mary Bell, a child
killer; Maxine Carr; Jon Venables, one of James Bulger's killers; various IRA prisoners; and Abu Hamza, the controversial Muslim cleric.

 Fitzgerald is currently the joint head of Doughty Street Chambers along with Geoffrey Robertson QC.

 Fitzgerald has been called to the Bar in a number of jurisdictions including Belize, Grenada and St Vincent, and has been granted rights of audience to appear
in cases in Hong Kong, Trinidad and Tobago, St Lucia, Bahamas, and the British Virgin Islands.

 He is also a trustee and patron of a number of charities including The Death Penalty Project and The Longford Trust.
</item 8>

<item 9>
Edmund Bartley-Denniss
Sir Edmund Robert Bartley Bartley-Denniss KC (9 April 1854 – 20 March 1931), born Edmund Robert Bartley Denniss, was a barrister, prominent Freemason and
Conservative Party Member of Parliament in the United Kingdom.

 He was also a pioneer of the sport of cycling in Britain.
</item 9>

<item 10>
Pupil master
Occasionally, a pupil barrister may undertake a third "six", extending the training period a further six months.

 At the end of pupillage, to continue practising the law, a barrister may attempt to become a tenant in a set of barristers' chambers, or find a position as an
employed barrister.
</item 10>

<item 11>
Temple Bar, London
Temple Bar was the principal ceremonial entrance to the City of London on its western side from the City of Westminster.

 It is situated on the historic royal ceremonial route from the Tower of London to the Palace of Westminster, the two chief residences of the mediaeval English
monarchs, and from the Palace of Westminster to St Paul's Cathedral.

 The road east of Temple Bar and within the City is Fleet Street, the road to the west, in Westminster, is The Strand.

 At Temple Bar the Corporation of the City of London formerly erected a barrier to regulate trade into the City.

 The 19th century Royal Courts of Justice are located next to it on its north side, having been moved from Westminster Hall.

 To its south is the Temple Church and the Inner Temple and Middle Temple Inns of Court.

 As the most important entrance to the City of London from Westminster, it was formerly long the custom for the monarch to halt at Temple Bar before entering
the City of London, in order for the Lord Mayor to offer the Corporation's pearl-encrusted Sword of State as a token of loyalty.
</item 11>

<item 12>
Doughty Street Chambers
Doughty Street Chambers is a British set of barristers' chambers situated in Bristol, Manchester and London's Doughty Street, undertaking criminal justice,
public law, immigration, employment, human rights and civil liberties work.
</item 12>

<item 13>
Mónica Feria Tinta
Mónica Feria Tinta is a leading public international lawyer.

 She practises as a Barrister at 20 Essex Street Chambers.

 In 2000 she became the first Peruvian-born lawyer to receive the Diploma of the Hague Academy of International Law in history.

 Her litigation work led to the first international human rights court decision ordering the prosecution of a former Head of State for crimes under
international law.

 She was awarded the Inge Genefke International Award for her work as an international lawyer in 2006 and was co-recipient of the Gruber Justice Prize 2007, for
her contributions advancing the cause of justice as delivered through the legal system.

 She is a member of the Bar of England and Wales, and the American Society of International Law.
</item 13>

<item 14>
Doughty Street
Doughty Street is a broad tree lined street in the Holborn district of the London Borough of Camden.

 The southern part is a continuation of the short John Street, which comes off Theobald's Road.

 The northern part crosses Guilford Street and ends at Mecklenburgh Square.

 The street is named after a landlord of the area at the time it was built, Henry Doughty.
</item 14>

<item 15>
Justin Smith (milliner)
Justin Smith (born 1978) is a leading British milliner based in London.

 He creates bespoke millinery under the J Smith Esquire brand for a portfolio of private clients that includes Angelina Jolie, Brad Pitt and Amal Clooney.

 Smith's hats have been exhibited around the world, and have been acquired by such museums as the Fashion Institute of Technology in New York and the Victoria &
Albert Museum in London for Hats: An Anthology curated by Stephen Jones.

 His work is in continuous demand by stylists and photographers for the quality style press.

 He has been visiting lecturer at London's Royal College of Art and has conducted seminars and teaching workshops for the British Council.
</item 15>

<item 16>
Guglielmo Verdirame
Guglielmo Verdirame (born in Reggio di Calabria, Italy) is a Professor of International Law at King's College London in the Department of War Studies and the
School of Law.

 He was previously a university lecturer in law at the University of Cambridge, Faculty of Law, and a Fellow of the Lauterpacht Centre for International Law.

 He practises as a barrister at 20 Essex Street Chambers.
</item 16>

<item 17>
18 Doughty Street
18 Doughty Street was a British political Internet-based broadcaster that hosted a webcast as its chief product.

 It began broadcasting at 18:55 on 10 October 2006, from its studio at 18 Doughty Street in the Bloomsbury area of London, and ceased broadcasting at 23:00 on
Thursday 8 November 2007.

 It claimed to be Britain's first Internet-based TV station.
</item 17>

<item 18>
Barry Rose
Barry Michael Rose OBE, FRAM, FRSCM, Hon.D.Mus, Hon.FGCM, Hon FRCO, M.Univ., (Surrey), born 24 May 1934) is a choir trainer and organist.

 He is best known for founding the choir and the pattern of daily sung Worship at the new Guildford Cathedral in 1961, and later, on 29 July 1981, directing the
music at the wedding of Charles, Prince of Wales and Diana, Princess of Wales formerly Lady Diana Frances Spencer, at St Paul's Cathedral in London.
</item 18>

<item 19>
Pamela Gilbert
Pamela B. Gilbert (born October 3, 1958) is an American lawyer and has been a partner of the law firm Cuneo Gilbert & LaDuca, LLP since 2003, where she heads
the firm's lobbying practice.

 Gilbert is a noted consumer rights advocate who has testified before Congress over fifty times and made dozens of appearances in the national print and
electronic media.
</item 19>

<item 20>
Pupil master
A pupil master ('pupilmaster' or 'pupil-master') or in the case of a female barrister, 'pupil mistress' etc., is the former name given to an experienced
barrister who a pupil shadows during their pupillage.

 The term pupil master or mistress has now been replaced by the term 'pupil supervisor'.

 Barristers are called to the Bar via one of the four Inns of Court upon successful completion of the BPTC and having undertaken a required number of
"qualifying sessions" in their chosen Inn of Court.

 In most cases, the newly called barrister is then required to undertake training for a period of at least a year before the barrister can start their own
private practice.

 This training period is known as pupillage, usually split into two periods of six months known as "sixes".

 The first "six" is a non-practising six, during which the pupil will shadow their pupil master; the second is usually a practising "six", when the pupil, with
their pupil master's permission, can undertake the supply of legal services and exercise rights of audience in court.
</item 20>
=== END ITEM id=fb6eafd57ba99c68 ===

=== ITEM id=a5e43c11077a368c ===
Gold sentences and facts:
Sentence 0: `` Go Tell It on the Mountain '' is an African - American spiritual song , compiled by John Wesley Work , Jr. , dating back to at least 1865 , that has been sung and recorded by many gospel and secular performers . It is considered a Christmas carol because its original lyrics celebrate the Nativity of Jesus :
  Fact 0.0: 'Go Tell It on the Mountain' is an African-American spiritual song.
  Fact 0.1: 'Go Tell It on the Mountain' was compiled by John Wesley Work, Jr.
  Fact 0.2: 'Go Tell It on the Mountain' dates back to at least 1865.
  Fact 0.3: 'Go Tell It on the Mountain' has been sung and recorded by many gospel performers.
  Fact 0.4: 'Go Tell It on the Mountain' has been sung and recorded by many secular performers.
  Fact 0.5: 'Go Tell It on the Mountain' is considered a Christmas carol.
  Fact 0.6: The original lyrics of 'Go Tell It on the Mountain' celebrate the Nativity of Jesus.
  Fact 0.7: 'Go Tell It on the Mountain' is considered a Christmas carol because its original lyrics celebrate the Nativity of Jesus.

Retrieved items:
<item 1>
Go Tell It on the Mountain (song)
Yule Cat Yule Lads Zwarte Piet Gift - bringers Saint Nicholas Santa Claus List of Christmas gift - bringers by country Traditions Advent calendar Advent candle
Advent wreath Boar 's Head Feast Candle arches Cards Carols by Candlelight Cavalcade of Magi Crackers Decorations Events and celebrations Feast of the Seven
Fishes Flying Santa Google Santa Tracker Hampers Las Posadas Letters Lights Markets Meals and feasts Moravian star Nine Lessons and Carols NORAD Tracks Santa
Nutcrackers dolls Ornaments Parades list Piñatas Pyramids Räuchermann Seals Secret Santa Spanbaum Stamps Stockings Tree Twelve Days Wassailing Windows Yule Goat
Yule log By country Australia and New Zealand Denmark Germany Hawaii Hungary Iceland Indonesia Ireland Mexico Norway Philippines Poland Romania Russia Scotland
Serbia Sweden Ukraine Music Carols list Hit singles UK Hit singles US Music books Carols for Choirs The Oxford Book of Carols The New Oxford Book of Carols Piae
Cantiones Other media Films Poetry `` Old Santeclaus with Much Delight '' `` A Visit from St. Nicholas '' Television specials Yule Log In modern society Advent
Conspiracy Black Friday ( partying ) Black Friday ( shopping ) Bronner
</item 1>

<item 2>
“In the Pines,” also called “Where Did You Sleep Last Night?” and “Black Girl,” is a traditional Appalachian folk song combining themes from two unknown songs
dating at least to the 1870s. First printed in 1917, it developed many versions featuring pines, a long train, and sometimes decapitation. Bill Monroe
popularized a bluegrass version; Lead Belly recorded several influential interpretations but did not write it. Cajun musician Nathan Abshire adapted it as “Pine
</item 2>

<item 3>
Go Tell It on the Mountain (song)
Charles ( 1997 ) . God 's Long Summer . Princeton . p. 47 . ISBN 9780691130675 . Jump up ^ Whitburn , Joel ( 2008 ) . Hot Country Songs 1944 to 2008 . Record
Research , Inc. p. 241 . ISBN 0 - 89820 - 177 - 2 . Jump up ^ `` Firestone Your Favorite Christmas Music - Volume Three - 1964 '' . DLF Music Transfer. 2006 .
Christmas Christmas Eve Children 's Day Boxing Day Nochebuena Saint Nicholas Day St.
</item 3>

<item 4>
In the Pines
Loretta Lynn recorded a cover for her 2016 album Full Circle . The Journeymen recorded a cover of this song , titled `` Black Girl '' , for their eponymous
album in 1961 . The Finnish rock group Lasten Hautausmaa recorded a cover of the song in Finnish with the name `` Tyttöni '' ( `` My Girl '' ) to close their
2015 eponymous debut LP. ( 1 ) ( 2 ) In popular culture ( edit ) In film ( edit ) A version of the song is sung during Elia Kazan 's 1960 film , Wild River . A
few lines of the song are sung by Sissy Spacek in the Loretta Lynn biopic , Coal Miner 's Daughter . In literature ( edit ) Danzy Senna titled her memoir ``
Where Did You Sleep Last Night ? A Personal History '' after this song in memory of her paternal grandmother .
</item 4>

<item 5>
Go Tell It on the Mountain (song)
Marsh does not document this claim , but notes that Hamer was highly active in civil rights work beginning in the 1950s , and that the use of the Exodus story
and the singing of spirituals played a central role in her activities . Little Big Town 's 2006 non-album single version reached No. 35 on the Hot Country Songs
chart . Other artists who have recorded the song ( chiefly on either Christmas - themed music albums or collections of spirituals or folk songs ) include : 195
? : Mahalia Jackson on the album Silent Night , Holy Night 1960 : Bobby Darin on the album The 25th Day of December 1964 : Gordon MacRae on the album Firestone
Presents Your Christmas Favorites , Volume 3 1964 : Bing Crosby and Frank Sinatra on the album 12 Songs of Christmas 1964 : Simon & Garfunkel on the album
Wednesday Morning ,
</item 5>

<item 6>
“Go Tell It on the Mountain” is an African American spiritual dating to at least 1865, compiled by John Wesley Work Jr. and published in 1909. Its lyrics
celebrate Jesus’ birth, making it a Christmas carol. In 1963, Peter, Paul and Mary adapted it as “Tell It on the Mountain,” using Exodus imagery that evoked the
Civil Rights movement; their single reached No. 33 in the US in 1964. Little Big Town’s
</item 6>

<item 7>
What a Friend We Have in Jesus
In some settings , the lyrics have been matched to other tunes such as the Welsh `` Calon Lân '' ( originally wedded to the Welsh poem translated as `` A Pure
Heart '' ) . What a Friend We Have In Jesus Performed by the Onward Brass Band Problems playing this file ? See media help . Contents ( hide ) 1 Renditions 1.1
In Asia 2 In popular culture 3 Published versions 4 References 5 External links Renditions ( edit ) Washington Phillips , as `` Jesus Is My Friend '' ( 1928 ,
Columbia Records ) Bing Crosby ( 1951 , Beloved Hymns ) Rosemary Clooney ( 1959 , Hymns from the Heart , MGM Records ) Ella Fitzgerald with the Ralph Carmichael
Choir ( 1967 , Brighten the Corner ) Aretha Franklin ( 1972 , Amazing Grace ) Alan Price used the tune for his song `` Changes '' in the 1973 film O Lucky Man !
, which was reused in a Volkswagen commercial of the same name with Paula Hamilton in the 1980s .
</item 7>

<item 8>
What a Friend We Have in Jesus
Glen Campbell ( 1989 , Favorite Hymns ) Driving Miss Daisy ( 1989 ) sung at Little Friendship Baptist Church in Atlanta , Georgia Ike & Tina Turner ( 1974 , The
Gospel According to Ike & Tina ) The John Tesh Project ( 2000 , Pure Hymns ) Amy Grant recorded it as part of the medley `` What a Friend We Have in Jesus / Old
Rugged Cross / How Great Thou Art '' on her 2002 studio album Legacy ... Hymns and Faith , and later included on her 2015 compilation album Be Still and Know
... Hymns & Faith . Alan Jackson ( 2006 , Precious Memories ) Brad Paisley ( 2008 , Play ) Ronnie Milsap ( 2009 , Then Sings My Soul ) Monty Alexander ( 2013 ,
Uplift 2 ) In asia ( edit ) In Japan , the hymn 's title was originally translated as `` Itsukushimi Fukaki '' ( いつくしみ 深き , lit . `` Merciful '' ) , which is
what it is best known by .
</item 8>

<item 9>
Go Tell It on the Mountain (song)
on the album ( various artists ) 2003 : The Blind Boys of Alabama on the album Go Tell It on the Mountain 2004 : James Taylor on the album A Christmas Album
2007 : Toby Keith on the album A Classic Christmas 2008 : Needtobreathe on the album An Alternative Christmas ( various artists ) 2008 : Sheryl Crow on the
album Home for Christmas 2009 : Big Daddy Weave on the album Christ Is Come 2012 : Pentatonix on the album PTXmas 2013 : David Crowder Band on the album Wow
Christmas : 30 Top Christian Artists and Holiday Songs 2015 : Hunter Hayes on the album Country Faith Christmas ( various artists ) 2016 : Jennifer Nettles on
the album To Celebrate Christmas 2016 : Sarah McLachlan on the album Wonderland 2016 : Blues Traveler on Go Tell It On The Mountain ( single ) 2017 : Hanson (
band ) - mashup of ' Joy To The World ' and ' Go Tell It On The Mountain ' ( ' Joy To The Mountain ' ) on the album Finally It 's Christmas References ( edit )
Jump up ^ Marsh ,
</item 9>

<item 10>
Go Tell It on the Mountain (song)
Unsourced material may be challenged and removed . ( December 2016 ) ( Learn how and when to remove this template message ) In 1963 , the musical team Peter ,
Paul and Mary , along with their musical director Milt Okun , adapted and rewrote `` Go Tell It on the Mountain '' as `` Tell It on the Mountain '' , their
lyrics referring specifically to : Exodus and using the phrase `` Let my people go , '' but referring implicitly to the Civil Rights struggle of the early 1960s
. This version became a moderately successful single for them ( US # 33 pop , 1964 ) . According to Religious Studies professor and Civil Rights historian
Charles Marsh , it was African American Civil Rights leader Fannie Lou Hamer who combined this song with the spiritual `` Go Down Moses , '' taking the last
line of the chorus , `` Let my people go '' and substituting it in the chorus of `` Go Tell It on the Mountain . ''
</item 10>

<item 11>
Go Tell It on the Mountain (song)
Christmas Christmas Eve Children 's Day Boxing Day Nochebuena Saint Nicholas Day St. Stephen 's Day Sol Invictus Yule In Christianity Biblical Magi Adoration of
the Magi Adoration of the Shepherds Advent Angel Gabriel Annunciation Annunciation to the shepherds Baptism of the Lord Bethlehem Christingle Christmastide
Epiphany Herod the Great Jesus Joseph Mary Massacre of the Innocents flight into Egypt Nativity Fast Nativity of Jesus in art in later culture Nativity scene
Saint Nicholas Star of Bethlehem Twelfth Night In folklore Badalisc La Befana Belsnickel Caganer Christkind Ded Moroz Elves Father Christmas Grýla Jack Frost
Joulupukki Knecht Ruprecht Korvatunturi Krampus Mikulás Miner 's figure Mrs. Claus Nisse / Tomte North Pole Old Man Winter Olentzero Père Fouettard Père Noël
Rudolph the Red - Nosed Reindeer Saint Lucy Santa 's reindeer Santa 's workshop Sinterklaas Tió de Nadal Vertep Yule Cat Yule Lads Zwarte Piet Gift - bringers
Saint Nicholas Santa Claus List of
</item 11>

<item 12>
In the Pines
Fred Gerlach 's version , titled `` Little Girl '' , appears on his album Twelve - String Guitar , released on Folkways Records in 1962 . Doc Watson often
performed the song , and a live recording exists , dating from the 1960s . Marianne Faithfull recorded a version of the song for her 1965 album Come My Way .
Jackson C. Frank recorded `` In The Pines '' , which was released on the unreleased tracks and demos compilation Fixin ' to Die . Tiny Tim 's version is the B -
side of his single `` April Showers '' , in 1966 . Grateful Dead recorded the song on July 17 , 1966 . It appears on their 2001 box set , The Golden Road .
Jerry Reed recorded a version on Jerry Reed Explores Guitar Country , released in 1969 . Long John Baldry 's `` Black Girl '' , a duet with Maggie Bell ,
appears on his 1971 album It Ai n't Easy . A rendition also appears on Long John Baldry Trio - Live ( 1999 ) .
</item 12>

<item 13>
Go Tell It on the Mountain (song)
Go Tell It on the Mountain ( song ) - wikipedia Go Tell It on the Mountain ( song ) Jump to : navigation , search Go Tell It on the Mountain by unknown Genre
Christmas , spiritual Language English Published 1909 `` Go Tell It on the Mountain '' is an African - American spiritual song , compiled by John Wesley Work ,
Jr. , dating back to at least 1865 , that has been sung and recorded by many gospel and secular performers . It is considered a Christmas carol because its
original lyrics celebrate the Nativity of Jesus : `` Go tell it on the mountain , over the hills and everywhere ; go tell it on the mountain , that Jesus Christ
is born . '' Recording artists ( edit ) This section needs additional citations for verification . Please help improve this article by adding citations to
reliable sources . Unsourced material may be challenged and removed .
</item 13>

<item 14>
Wade in the Water
The story follows the lives of three characters before , during , and after the great Johnstown Flood of 1889 . Selective list of recordings ( edit ) This
section does not cite any sources . Please help improve this section by adding citations to reliable sources . Unsourced material may be challenged and removed
. ( February 2017 ) ( Learn how and when to remove this template message ) The first commercially recorded version of the song was released by Paramount Records
( sung by Sunset Four Jubilee Singers in 1925 ) , as `` Good News Chariot 's Coming and Wade in the Water '' .
</item 14>

<item 15>
Go Tell It on the Mountain (song)
Log In modern society Advent Conspiracy Black Friday ( partying ) Black Friday ( shopping ) Bronner 's Christmas Wonderland Christmas club Christmas creep
Christmas Day ( Trading ) Act 2004 Christmas Lectures Christmas Mountains Christmas truce Controversies Cyber Monday Economics Giving Tuesday El Gordo Holiday
season In July In August Leon Day NBA games NFL games Puritan New England American Civil War Post-War United States Running of the Santas SantaCon Santa 's
Candy Castle Small Business Saturday Super Saturday Virginia O'Hanlon White Christmas Winter festivals WWE Tribute to the Troops Xmas Food and drink Dinner
Joulupöytä Julebord Kūčios Réveillon Twelve - dish supper Smörgåsbord Wigilia Sweets bûche de Noël Cake Candy cane Cookies Fruitcake Gingerbread Kourabiedes
Melomakarono Mince pie Pavlova Pecan pie Pumpkin pie Pudding Rosca de reyes Szaloncukor Turrón Soup Menudo Sauce Cranberry sauce Beverages Apple cider
Champurrado Eggnog Mulled wine Smoking Bishop Ponche crema Dumpling Hallaca Tamale Meat Ham Roast goose Romeritos Turkey Stuffing Portal Retrieved
</item 15>

<item 16>
Where Have All the Flowers Gone?
Johnny Rivers had a 1965 top 40 hit in the US with a folk rock version , reaching # 26 on the Billboard Hot 100 and # 9 in Canada . Grady Martin released an
instrumental version in 1965 on his Instrumentally Yours album . Harry Belafonte has made one recording of it at a benefit concert in Stockholm , Sweden , 1966
on the album BEL - 1 . Lester Flatt and Earl Scruggs included the song on their 1968 album Changin ' Times . Walter Jackson recorded a R & B version in Chicago
for Okeh records in 1967 . Jazz guitarist Wes Montgomery recorded an instrumental version in his trademark style on the 1968 LP Road Song In 1969 , Rufus Harley
recorded a jazz instrumental version on his trademark bagpipes , but the track was never commercially released until it was included in his posthumously
released limited edition collection Courage - The Atlantic Recordings in 2006 . The Landsmen released the song as a 45 single on Arvee . Bill Anderson recorded
the song on his eponymous 1971 album .
</item 16>

<item 17>
Go Tell It on the Mountain (song)
Dumpling Hallaca Tamale Meat Ham Roast goose Romeritos Turkey Stuffing Portal Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Go_Tell_It_on_the_Mountain_(song)&oldid=812507828 '' Categories : Christmas carols Songs about mountains Songs about
Jesus Mahalia Jackson songs Peter , Paul and Mary songs Hidden categories : Articles needing additional references from December 2016 All articles needing
additional references Talk About Wikipedia Deutsch Italiano Svenska Tagalog Edit links This page was last edited on 28 November 2017 , at 06 : 07 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 17>

<item 18>
Go Tell It on the Mountain (song)
3 AM 1965 : Ray Conniff Singers on the album Here We Come A-Caroling 1971 : Bob Marley and the Wailers featuring Peter Tosh on the album The Best of The Wailers
1981 : Anne Murray on the album Christmas Wishes 1990 : Dolly Parton on the album Home for Christmas 1993 : Bruce Cockburn on the album Christmas 1996 : Vanessa
L. Williams on the album Star Bright 1998 : Cece Winans on the album His Gift 1999 : Garth Brooks on the album Garth Brooks and the Magic of Christmas 1999 :
Jewel on the album Joy : A Holiday Collection 2001 : Candi Staton on the album Christmas in My Heart 2001 : Fred Hammond on the album Christmas ... Just
Remember 2001 : Sara Evans on the album Country Christmas 2001 2002 : Jim Nabors on the album Jim Nabors Christmas 2003 : Oh Susanna on the album Maybe This
Christmas Too ?
</item 18>

<item 19>
In the Pines
A rendition also appears on Long John Baldry Trio - Live ( 1999 ) . Link Wray recorded two versions titled `` Georgia Pines '' and `` In the Pines '' on his
1973 folk rock release Beans and Fatback . Gene Clark recorded the song for his 1977 album Two Sides to Every Story . Charlie Feathers recorded a version in the
1980s in Memphis . The Oak Ridge Boys recorded `` In the Pines '' on their 1983 album , Deliver . Dolly Parton 's version appears on her 1994 album Heartsongs :
Live from Home . Odetta recorded the song for her 2001 Lead Belly tribute album , Looking for a Home -- Thanks to Leadbelly . Pete Seeger 's version of `` Black
Girl '' appears on the 2002 Smithsonian Folkways re-release of recordings from the 1950s and 1960s entitled American Favorite Ballads , Vol. 1 . Josh White 's
version of `` Black Girl '' appears on his 1955 album , 25th Anniversary : The Story of John Henry , A Musical Narrative .
</item 19>

<item 20>
What a Friend We Have in Jesus
and piano score for `` What a Friend We Have in Jesus '' at HymnSite.com `` What a Friend We Have in Jesus '' Mp3 and lyrics ( hide ) Washington Phillips
Original Columbia 78 rpm records ( chronological ) `` Lift Him Up That 's All '' / `` Take Your Burden to the Lord and Leave It There '' `` Denomination Blues
-- Part 1 '' / `` Denomination Blues -- Part 2 '' `` Mother 's Last Word to Her Son '' / `` Paul and Silas in Jail '' `` What Are They Doing in Heaven Today ''
/ `` Jesus Is My Friend '' `` I Am Born to Preach the Gospel '' / `` Train Your Child '' `` A Mother 's Last Word to Her Daughter '' / `` I 've Got the Key to
the Kingdom '' `` I Had a Good Father and Mother '' / `` The Church Needs Good Deacons '' Later song releases `` You Ca n't Stop a Tattler -- Part 1 '' `` You
Ca n't Stop a Tattler -- Part 2 '' Related articles List of songs ( with recording & catalogue details ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 20>
=== END ITEM id=a5e43c11077a368c ===

=== ITEM id=d8e3e400743b74ad ===
Gold sentences and facts:
Sentence 0:  It consists of a duet featuring vocalists Dave Hemingway and Briana Corrigan.
  Fact 0.0: The described act consists of a duet.
  Fact 0.1: Dave Hemingway is a vocalist featured in the duet.
  Fact 0.2: Briana Corrigan is a vocalist featured in the duet.
Sentence 1: Briana Corrigan (born 30 May 1965) is a Northern Irish singer.
  Fact 1.0: Briana Corrigan was born on 30 May 1965.
  Fact 1.1: Briana Corrigan is a Northern Irish singer.

Retrieved items:
<item 1>
Quiet in Heaven/Song of Liberty
"Quiet in Heaven"/"Song of Liberty" is a double A-side single, and is the only official release, by Faith No Man (stylised as Faith•No Man•), before the
majority of their members quit and formed Faith No More.

 The songs have not appeared in any of the band's compilation albums and have not been performed live since Mike Morris left the band.
</item 1>

<item 2>
A Little Time
"A Little Time" is a song by The Beautiful South, and is the band's only single to reach number 1 in the UK Singles Chart.

 It consists of a duet featuring vocalists Dave Hemingway and Briana Corrigan.
</item 2>

<item 3>
Late Night Final
Late Night Final is the second studio album (and first full-length album after the mini-album "Richard Hawley" released six months earlier) from musician
Richard Hawley, released in the UK in October 2001 by Setanta Records.

 Named after the cry of vendors selling the "Sheffield Star" evening newspaper on the streets of his home city, it was released to positive reviews.

 A single, "Baby, You're My Light" was released from the album in February 2002, reaching #81 in the UK singles chart.
</item 3>

<item 4>
Leave Them Boys Alone
"Leave Them Boys Alone" is a song recorded by American country music artist Hank Williams Jr. with Waylon Jennings and Ernest Tubb.

 It was released in May 1983 as the second single from Williams' album "Strong Stuff".

 The song reached number 6 on the "Billboard" Hot Country Singles chart.

 It was written by Williams, Dean Dillon, Gary Stewart and Tanya Tucker.

 The song is notable for its combination of two singers associated with the outlaw movement with a country legend from the honky tonk days and golden age of the
Grand Ole Opry.

 Outlaw singers like Williams and Jennings saw themselves as taking country music back to its raw, honky tonk roots, and recording an up tempo song with Tubb
(who would never have received radio airplay in the late 1970s and early 80's) and reaching #6 was a slap in the face to the proponents of the country pop
sound.

 The lyrics of the song, much like Williams' "Family Tradition" echo the sentiment that the outlaw singers and their current escapades were predated by the hard
living honky tonkers of the 1950s such as Hank Williams, Sr.
</item 4>

<item 5>
The Closer You Get...
The Closer You Get... is the seventh studio album by country music band Alabama, released in 1983.

 All three singles from this album — "The Closer You Get", "Lady Down on Love" and "Dixieland Delight" — reached Number One on the Hot Country Songs charts in
1983.

 "She Put the Sad in All His Songs" was also recorded by Ronnie Dunn (who formed the duo Brooks & Dunn with Kix Brooks in 1991) and was released by him as a
single in 1983.
</item 5>

<item 6>
Dave Hemingway
Dave Hemingway (born David Robert Hemingway, 20 September 1960) is an English musician and songwriter, and was a vocalist for the Hull-based band The Beautiful
South until they disbanded in 2007.

 Previously he had been a member of The Housemartins.
</item 6>

<item 7>
Graph query row:
person: Briana Corrigan
nationality: Northern Irish
country: None
country_name: None
connected_person: None
person_relationship: None
creative_work: None
work_relationship: None
</item 7>

<item 8>
Houston (Means I'm One Day Closer to You)
"Houston (Means I'm One Day Closer to You)" is a song written by Larry Gatlin and recorded by American country music group Larry Gatlin & the Gatlin Brothers
Band.

 It was released in September 1983 as the first single from the album ""Greatest Hits Vol.

 II"" then included to first track of ""Not Guilty"" (1984).

 "Houston (Means I'm One Day Closer to You)" was the group's third and last number one on the country chart.

 The single went to number one for two weeks and spent a total of fifteen weeks on the country chart.
</item 8>

<item 9>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 9>

<item 10>
He Will Have His Way
He Will Have His Way is a compilation album featuring male Australian and New Zealand musicians performing songs written by Neil Finn and Tim Finn (The Finn
Brothers), who are best known as members of Split Enz and Crowded House.

 It was released on 12 November 2010 and is a sequel to "She Will Have Her Way", a 2005 album featuring female Australian and New Zealand musicians.

 The two albums were later released together with extra tracks as the double CD "They Will Have Their Way".
</item 10>

<item 11>
The Time Is Now (John Cena song)
"The Time Is Now" is a song by professional wrestler, actor, and hip hop musician John Cena.

 It is the current entrance theme Cena uses as he makes his entrance to the ring.

 Currently wrestling for WWE, Cena recorded the song in 2005 for his debut studio album, "You Can't See Me".
</item 11>

<item 12>
Breathing Your Love
"Breathing Your Love" is a song by the Swedish singer Darin featuring vocals by singer Kat DeLuna and the first single from "Flashback".

 The song co-written by Darin with RedOne, Bilal Hajji and Novel was released to radio stations and as a digital download in Sweden on 8 October 2008.

 The single was released in Finland and is also the first single from Darin to be released in the United Kingdom in January 2010.

 In October 2009 Swedish astronaut Christer Fuglesang took 2 copies of the single into space with him, as his daughter is a Darin fan, a photo of the disc can
be seen with earth in the distance can be found on the official Darin website.
</item 12>

<item 13>
Takes a Little Time (Amy Grant song)
"Takes a Little Time" was a maxi-single released in 1997 (see 1997 in music) to promote Amy Grant's album "Behind the Eyes", which was also released that year.

 "Takes a Little Time" included two songs from "Behind the Eyes", as well as a new version of Grant's 1982 Christian radio hit, "El Shaddai".

 The maxi-single was also an enhanced CD (ECD), meaning it had a video that consumers could watch when they put it in their home computer.

 The ECD portion of the CD contained a live acoustic version of the song After the Fire, which Grant later released on her 2003 album "Simple Things"; Grant
stated on Oprah that she had written the song for her mother.
</item 13>

<item 14>
Come from the Heart
"Come from the Heart" is a country music song written by Richard Leigh and Susanna Clark and published in 1987.

 It is most known through the 1989 single by Kathy Mattea, released in conjunction with her album "Willow in the Wind", though the song was first recorded and
released on the 1987 Don Williams album "Traces" and also released in 1988 by Clark's husband on his album "Old Friends".
</item 14>

<item 15>
Range Life (song)
The single was not commercially released in the USA; it was issued by the band's UK label at the time, Big Cat.

 Both B-sides are outtakes from the "Crooked Rain, Crooked Rain" sessions and are included on the 2004 of that album.

 This song was one of many to be included in the group's greatest hits album "".
</item 15>

<item 16>
Takes a Little Time (Total Contrast song)
"Takes a Little Time" is a 1985 dance hit by British, techno-soul, duo, Total Contrast.

 Their debut American release went to number one on the U.S. dance chart for one week.

 "Takes a Little Time" did not make the Hot 100 but, peaked at number eighty on the R&B singles chart.
</item 16>

<item 17>
Burn Your Playhouse Down – The Unreleased Duets
Burn Your Playhouse Down – The Unreleased Duets is the 60th and final studio album by American country music singer George Jones released on August 19, 2008 on
the Bandit Records label.

 It features duets never before released, including some that were cut from his 1994 duets album "The Bradley Barn Sessions".

 The only new recording in the collection is "You And Me And Time", a song Jones recorded with his daughter by Tammy Wynette, Georgette.

 A music video accompanied the song.

 The album features several duets with artist from outside the country music pantheon, including Mark Knopfler, Leon Russell, and Keith Richards.

 The album peaked at number 15 on the Billboard country albums chart.

 Of the album's title track, Andrew Meuller of "Uncut" opined in July 2013, "The segue from Richards trying to sing like Jones to Jones actually singing like
Jones is hilarious."
</item 17>

<item 18>
Just a Little Time
Just a Little Time is an album by Lynsey de Paul.

 It was originally released in 30 September 1994 on the Music Deluxe (catalogue number MSCD9) label but has since been released on the Tring International PLC
label (catalogue number JHD128) and on Arc Records/The Magic Collection (Catalogue number MEC 949080).

 All of the songs on the album are written or co-written by de Paul.

 The songs "Sugar Me", Getting a Drag", "Storm in a Teacup and "Dancing on a Saturday Night" are radical re-recordings of her earlier hits performed in an
updated and uptempo fashion.

 "Won't Somebody Dance with Me" is still performed as a ballad, but has been updated and extended with an extra refrain.

 Never before released songs on the album include the ballads "Words Don't Mean A Thing" and title track "Just a Little Time" as well as the more uptempo
"Instant Love" and "Now & Then".
</item 18>

<item 19>
Little Eyes
Little Eyes or Little Lize (Lil' Lize) is a folksong that is popular in Cornwall, England, UK, although it originated in America.

 It was written by Buford Abner of the Swannee River Boys in the late 1940s or early 1950s.

 The first known recording is from the 1950s by an American harmony group called the Delta Rhythm Boys.
</item 19>

<item 20>
Last Time Around
Last Time Around is the third and final album by folk rock band Buffalo Springfield.

 Released 1968, it featured Neil Young, Stephen Stills, Richie Furay, Dewey Martin, Bruce Palmer, and Jim Messina, who also worked as producer and a recording
engineer.
</item 20>
=== END ITEM id=d8e3e400743b74ad ===

=== ITEM id=645e50a042847762 ===
Gold sentences and facts:
Sentence 0: Celebrity Notability ( known for ) Professional partner Status Trista Sutter Reality television star Louis Van Amstel Eliminated 1st on June 8 , 2005 Evander Holyfield Professional boxer Edyta Sliwinska Eliminated 2nd on June 15 , 2005 Rachel Hunter Supermodel & actress Jonathan Roberts Eliminated 3rd on June 22 , 2005 Joey McIntyre New Kids on the Block singer Ashly DelGrosso Third place on June 29 , 2005 John O'Hurley Actor & game show host Charlotte Jorgensen Runner - up on July 6 , 2005 Kelly Monaco Actress Alec Mazo Winner on July 6 , 2005
  Fact 0.0: Trista Sutter is known for being a reality television star.
  Fact 0.1: Trista Sutter's professional partner is Louis Van Amstel.
  Fact 0.2: Trista Sutter was eliminated 1st on June 8, 2005.
  Fact 0.3: Evander Holyfield is a professional boxer.
  Fact 0.4: Evander Holyfield's professional partner is Edyta Sliwinska.
  Fact 0.5: Evander Holyfield was eliminated 2nd on June 15, 2005.
  Fact 0.6: Rachel Hunter is a supermodel and actress.
  Fact 0.7: Rachel Hunter's professional partner is Jonathan Roberts.
  Fact 0.8: Rachel Hunter was eliminated 3rd on June 22, 2005.
  Fact 0.9: Joey McIntyre is a New Kids on the Block singer.
  Fact 0.10: Joey McIntyre's professional partner is Ashly DelGrosso.
  Fact 0.11: Joey McIntyre finished in third place on June 29, 2005.
  Fact 0.12: John O'Hurley is an actor and game show host.
  Fact 0.13: John O'Hurley's professional partner is Charlotte Jorgensen.
  Fact 0.14: John O'Hurley finished as runner-up on July 6, 2005.
  Fact 0.15: Kelly Monaco is an actress.
  Fact 0.16: Kelly Monaco's professional partner is Alec Mazo.
  Fact 0.17: Kelly Monaco was the winner on July 6, 2005.

Retrieved items:
<item 1>
Dancing with the Stars (U.S. season 1)
Dancing with the Stars ( U.S. season 1 ) - wikipedia Dancing with the Stars ( U.S. season 1 ) Jump to : navigation , search Dancing with the Stars ( season 1 )
Country of origin United States No. of episodes 8 Release Original network ABC Original release June 1 -- July 6 , 2005 Additional information Celebrity winner
Kelly Monaco Professional winner Alec Mazo Season chronology Next → Season 2 The first season of Dancing with the Stars ( U.S. ) debuted on ABC on June 1 , 2005
. Six celebrities were paired with six professional ballroom dancers . Tom Bergeron and Lisa Canning were the hosts for this season . The judges were Carrie Ann
Inaba , Len Goodman , and Bruno Tonioli . The premiere drew over 13 million viewers , the second biggest summer debut ever for an American reality series after
Survivor . The second week climbed to 15 million viewers , and the show climbed to No. 1 in the summer 2005 TV season ratings , where it remained for the
remainder of the season . The season finale aired July 6 , 2005 .
</item 1>

<item 2>
Dancing with the Stars (U.S. season 1)
Rank by average Place Couple Total Number of dances Average John & Charlotte 199 8 24.9 Rachel & Jonathan 95 23.8 Kelly & Alec 179 8 22.4 Joey & Ashly 128 6
21.3 5 6 Trista & Louis 37 18.5 6 5 Evander & Edyta 45 15.0 Pro 's average chart ( edit ) Rank by average Place Couple Average Charlotte Jorgensen 24.9 6 Louis
van Amstel 21.8 Alec Mazo 20.6 Jonathan Roberts 19.4 5 5 Edyta Sliwinska 19.1 6 Ashly DelGrosso 16.
</item 2>

<item 3>
Dancing with the Stars (U.S. season 1)
They finished third . Scoring chart ( edit ) Couple Place 1 + 2 5 6 Kelly & Alec 13 17 30 21 26 22 + 25 = 47 25 + 30 = 55 John & Charlotte 20 26 46 24 21 27 +
27 = 54 27 + 27 = 54 Joey & Ashly 20 21 41 22 20 20 + 25 = 45 Rachel & Jonathan 20 24 44 26 25 Evander & Edyta 5 18 14 32 13 Trista & Louis 6 18 19 37 indicates
the eliminated couple that week indicates the returning couple that was last to be called safe indicates the winning couple indicates the runner - up couple
indicates the third place couple Red numbers indicate the couples with the lowest score for each week Green numbers indicate the couples with the highest score
for each week Average chart ( edit ) This table only counts for dances scored on a traditional 30 - point scale . Rank by average Place Couple Total Number of
dances Average John & Charlotte 199 8 24.
</item 3>

<item 4>
Dancing with the Stars (U.S. season 1)
6 , 7 ) Waltz `` Three Times A Lady '' -- Lionel Richie Evander & Edyta 18 ( 5 , 7 , 6 ) Cha - cha - cha `` Respect '' -- Aretha Franklin Kelly & Alec 13 ( 5 ,
4 , 4 ) Waltz `` I Have Nothing '' -- Whitney Houston John & Charlotte 20 ( 7 , 7 , 6 ) Cha - cha - cha `` September '' -- Earth , Wind & Fire Trista & Louis 18
( 6 , 6 , 6 ) Waltz `` Come Away with Me '' -- Norah Jones Week 2 ( edit ) Running order Couple Score Dance Music Result Rachel & Jonathan 24 ( 8 , 8 , 8 )
Rumba `` I Do n't Wanna Miss a Thing '' -- Aerosmith from Armageddon Bottom two Joey & Ashly 21 ( 8 , 7 , 6 ) Quickstep `` You 're The One That I Want '' --
John Travolta and Olivia Newton - John Safe Trista & Louis 19 ( 6 , 7 ,
</item 4>

<item 5>
Dancing with the Stars (U.S. season 1)
Jump up ^ `` Dancing with the Stars : Episode 105 '' . TV.com . Retrieved 2009 - 05 - 06 . Jump up ^ `` Dancing with the Stars : Episode 106 '' . TV.com .
Retrieved 2009 - 05 - 06 . External links ( edit ) Official website ( hide ) Dancing with the Stars ( U.S. TV series ) Seasons 5 6 7 8 9 10 11 12 13 14 15 16 17
18 19 20 21 22 23 24 25 Participants List of competitors Winners Celebrity Kelly Monaco Drew Lachey Emmitt Smith Apolo Anton Ohno Hélio Castroneves Kristi
Yamaguchi Brooke Burke Shawn Johnson Donny Osmond Nicole Scherzinger Jennifer Grey Hines Ward J.R.
</item 5>

<item 6>
Dancing with the Stars (U.S. season 1)
Unsourced material may be challenged and removed . ( August 2015 ) ( Learn how and when to remove this template message ) The six professionals and celebrities
that competed were : Celebrity Notability ( known for ) Professional partner Status Trista Sutter Reality television star Louis Van Amstel Eliminated 1st on
June 8 , 2005 Evander Holyfield Professional boxer Edyta Sliwinska Eliminated 2nd on June 15 , 2005 Rachel Hunter Supermodel & actress Jonathan Roberts
Eliminated 3rd on June 22 , 2005 Joey McIntyre New Kids on the Block singer Ashly DelGrosso Third place on June 29 , 2005 John O'Hurley Actor & game show host
Charlotte Jorgensen Runner - up on July 6 , 2005 Kelly Monaco Actress Alec Mazo Winner on July 6 , 2005 † Kelly Monaco returned for the All - Stars season ,
where this time she was paired with Valentin Chmerkovskiy . They finished third .
</item 6>

<item 7>
Dancing with the Stars (U.S. season 1)
Martinez Donald Driver Melissa Rycroft Kellie Pickler Amber Riley Meryl Davis Alfonso Ribeiro Rumer Willis Bindi Irwin Nyle DiMarco Laurie Hernandez Rashad
Jennings Jordan Fisher Professional Alec Mazo Cheryl Burke Julianne Hough Mark Ballas Derek Hough Kym Johnson Karina Smirnoff Peta Murgatroyd Tony Dovolani
Maksim Chmerkovskiy Witney Carson Valentin Chmerkovskiy Emma Slater Lindsay Arnold Spin - off Dancing with the Stars Junior Games Dancing with the Stars We
Dance ! Retrieved from `` https://en.wikipedia.org/w/index.php?title=Dancing_with_the_Stars_(U.S._season_1)&oldid=809378398 '' Categories : Dancing with the
Stars ( U.S. TV series ) 2005 American television seasons Hidden categories : Television season articles that use custom fields Infobox television season
articles that use the season name parameter Articles needing additional references from August 2015 All articles needing additional references Talk Contents
About Wikipedia Español Français Edit links This page was last edited on 8 November 2017 , at 18 : 55 .
</item 7>

<item 8>
Dancing with the Stars (U.S. season 1)
8 , 9 ) Freestyle `` I Am What I Am '' -- Gloria Gaynor Dance chart ( edit ) Highest scoring dance Lowest scoring dance Couple 5 6 Kelly and Alec Waltz Rumba
Jive Samba Viennese Waltz Foxtrot Paso doble Samba Freestyle John and Charlotte Cha - cha - cha Quickstep Tango Samba Viennese Waltz Foxtrot Paso doble
Quickstep Freestyle Joey and Ashly Cha - cha - cha Quickstep Jive Samba Viennese Waltz Foxtrot Paso doble Rachel and Jonathan Waltz Rumba Tango Samba Viennese
Waltz Evander and Edyta Cha - cha - cha Quickstep Jive Trista and Louis Waltz Rumba References ( edit ) Jump up ^ Associated Press ( 2005 - 06 - 08 ) . `` '
Dancing With the Stars ' Debuts in 2nd Place '' . FoxNews . Retrieved 2009 - 05 - 06 . Jump up ^ Maynard , John ( 2005 - 07 - 13 ) .
</item 8>

<item 9>
Dancing with the Stars (U.S. season 1)
Couples Highest Scoring Dances Lowest Scoring Dances Kelly & Alec Freestyle ( 30 ) Waltz ( 13 ) John & Charlotte Foxtrot , Paso doble , Quickstep & Freestyle (
27 ) Cha - cha - cha ( 20 ) Joey & Ashly Paso doble ( 25 ) Cha - cha - cha , Samba and Foxtrot ( 20 ) Rachel & Jonathan Tango ( 26 ) Waltz ( 20 ) Evander &
Edyta Cha - cha - cha ( 18 ) Jive ( 13 ) Trista & Louis Rumba ( 19 ) Waltz ( 18 ) Weekly scores and songs ( edit ) Unless indicated otherwise , individual
judges scores given in the charts below ( given in parentheses ) are listed in this order from left to right : Carrie Ann Inaba , Len Goodman , Bruno Tonioli .
Week 1 ( edit ) Running order Couple Score Dance Music Joey & Ashly 20 ( 7 , 7 , 6 ) Cha - cha - cha `` Crazy in Love '' -- Beyoncé Rachel & Jonathan 20 ( 7 , 6
,
</item 9>

<item 10>
Dancing with the Stars (U.S. season 1)
The season finale aired July 6 , 2005 . Contents ( hide ) 1 Couples 2 Scoring chart 2.1 Average chart 2.2 Pro 's average chart 3 Highest and lowest scoring
performances 4 Couples ' highest and lowest scoring performances 5 Weekly scores and songs 5.1 Week 1 5.2 Week 2 5.3 Week 3 5.4 Week 4 5.5 Week 5 5.6 Week 6 :
Finale 5.7 Dance off 6 Dance chart 7 References 8 External links Couples ( edit ) This section does not cite any sources . Please help improve this section by
adding citations to reliable sources . Unsourced material may be challenged and removed .
</item 10>
=== END ITEM id=645e50a042847762 ===
