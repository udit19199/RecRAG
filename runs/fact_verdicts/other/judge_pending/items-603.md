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

This file has 5 items.

=== ITEM id=18da5cbe8b67f83c ===
Gold sentences and facts:
Sentence 0: `` Too Much Time on My Hands '' is the second single released from Styx 's 1981 triple - platinum album Paradise Theatre . It was written and sung by Tommy Shaw , who also plays the lead guitar solo during the break in the song .
  Fact 0.0: 'Too Much Time on My Hands' is the second single released from Styx's 1981 triple-platinum album Paradise Theatre.
  Fact 0.1: 'Too Much Time on My Hands' was written by Tommy Shaw.
  Fact 0.2: 'Too Much Time on My Hands' was sung by Tommy Shaw.
  Fact 0.3: Tommy Shaw plays the lead guitar solo during the break in 'Too Much Time on My Hands'.

Retrieved items:
<item 1>
Closing Time (album)
wikipedia.org/w/index.php?title=Closing_Time_(album)&oldid=837596065 '' Categories : 1973 debut albums Albums produced by Jerry Yester Albums recorded at Sunset
Sound Recorders Albums recorded at United Western Recorders Asylum Records albums Folk rock albums by American artists Tom Waits albums Hidden categories :
Pages using citations with accessdate and no URL Good articles Articles with hAudio microformats Certification Table Entry usages for United Kingdom Talk Search
Contents About Wikipedia Български Čeština Dansk Español فارسی Français Italiano עברית ქართული Lietuvių 日本 語 Norsk Norsk nynorsk Polski Română Русский
Slovenčina Suomi Svenska Українська 11 more Edit links This page was last edited on 21 April 2018 , at 20 : 38 . Text is available under the Creative Commons
Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy .
</item 1>

<item 2>
Closing Time (album)
Jump up ^ `` Tom Waits : Album Guide '' . Rolling Stone . Archived from the original on September 19 , 2011 . Retrieved November 25 , 2015 . Jump up ^ Holden ,
Stephen ( April 26 , 1973 ) . `` Closing Time by Tom Waits Music Reviews '' . Rolling Stone . Retrieved April 23 , 2011 . ^ Jump up to : `` Discography Tom
Waits '' . irish-charts.com . Hung Medien . Retrieved July 26 , 2012 . Jump up ^ Welcome to the Neighborhood -- Meat Loaf at AllMusic . Retrieved July 26 , 2012
. Jump up ^ On the Border -- Eagles at AllMusic . Retrieved July 26 , 2012 . Jump up ^ Pursuit of Happiness -- Beat Farmers at AllMusic . Retrieved July 26 ,
2012 . Jump up ^ Black Music for White People -- Screamin ' Jay Hawkins at AllMusic . Retrieved July 26 , 2012 .
</item 2>

<item 3>
For What It's Worth
If I Could Turn Back Time '' `` Just Like Jesse James '' 1990s `` Heart of Stone '' `` You Would n't Know Love '' `` Baby I 'm Yours '' `` The Shoop Shoop Song
( It 's in His Kiss ) '' `` Love and Understanding '' `` Save Up All Your Tears '' `` Love Hurts '' `` Could 've Been You '' `` When Lovers Become Strangers ''
`` Oh No Not My Baby '' `` Whenever You 're Near '' `` Many Rivers to Cross '' `` Walking in Memphis '' `` One by One '' `` Not Enough Love in the World '' ``
The Sun Ai n't Gonna Shine Anymore '' `` Paradise Is Here '' `` Believe '' `` Strong Enough '' `` All or Nothing '' `` Dov'è l'amore '' 2000s `` The Music 's No
Good Without You '' `` Song for the Lonely '' `` Alive Again '' `` A Different Kind of Love Song '' `` When the Money 's Gone '' `` Love One Another '' 2010s ``
You Have n't Seen the Last of Me '' `` Woman 's World '' `` I Hope You Find It '' `` Take It Like a Man '' `` I Walk Alone '' Guest singles
</item 3>

<item 4>
Too Much Time on My Hands
2 on the Top Rock Tracks chart , and No. 4 on the RPM Top Singles chart of Canada . Contents ( hide ) 1 Personnel 2 In popular culture 3 References 4 External
links Personnel ( edit ) Tommy Shaw -- lead vocals , lead guitar Dennis DeYoung -- keyboards , backing vocals James Young -- rhythm guitar , backing vocals
Chuck Panozzo -- bass John Panozzo -- drums In popular culture ( edit ) The song enjoyed a small revival when The Tonight Show host Jimmy Fallon started talking
about the music video in April 2016 . This culminated with the episode on April 29 , 2016 when Fallon showed a shot - by - shot reenactment of the video with
him and guest Paul Rudd on the show . In this video Fallon plays the part of Dennis DeYoung and Rudd plays Tommy Shaw , with A.D. Miles as James Young , Seth
Herzog as John Panozzo , and Gerard Bradford as Chuck Panozzo . Tommy Shaw has commented positively and said he was impressed with Fallon 's vocals . References
( edit ) Jump up ^ `` Styx '' .
</item 4>

<item 5>
Closing Time (album)
Yester fronted production and the sessions were held almost immediately after Waits ' record deal , and were described `` quick and efficient . '' Waits was ``
nervous , but confident enough in his own material '' during the beginning of the sessions ; however , as the sessions progressed , Waits and Yester `` were
pulling against each other '' over the direction which the album would take , with Waits wanting a jazz - laden record and Yester more focused on producing a
folk - based album . Despite this , Waits was `` absolutely communicative '' with his fellow musicians , articulating his direction and using metaphors to
describe how he wanted the songs to sound . The sessions took a total of ten days , with the first two days focusing on `` getting used to ( the studio ) . ''
Both Waits and Yester wanted to record during the evening , but as no slots were available , it was recorded through the morning and afternoon `` from ten to
five every day . '' During the recording of `` Ol ' ' 55 '' , Seiter contributed backing vocals and `` came up with a perfect harmony line that started faintly
before the chorus even began . ''
</item 5>

<item 6>
Too Much Time on My Hands
Too Much Time on My Hands - Wikipedia Too Much Time on My Hands Jump to : navigation , search `` Too Much Time on My Hands '' Single by Styx from the album
Paradise Theatre B - side `` Queen of Spades '' Released March 1981 Format 7 '' Recorded 1980 Length 4 : 31 Label A&M Songwriter ( s ) Tommy Shaw Producer ( s )
Styx Styx singles chronology `` The Best of Times '' ( 1981 ) `` Too Much Time on My Hands '' ( 1981 ) `` Nothing Ever Goes as Planned '' ( 1981 ) `` The Best
of Times '' ( 1981 ) `` Too Much Time on My Hands '' ( 1981 ) `` Nothing Ever Goes as Planned '' ( 1981 ) `` Too Much Time on My Hands '' is the second single
released from Styx 's 1981 triple - platinum album Paradise Theatre . It was written and sung by Tommy Shaw , who also plays the lead guitar solo during the
break in the song . It reached No. 9 on the US Billboard Hot 100 , No. 2 on the Top Rock Tracks chart , and No.
</item 6>

<item 7>
Too Much Time on My Hands
Styx . External links ( edit ) Songfacts ( hide ) Styx Chuck Panozzo James `` J.Y. '' Young Tommy Shaw Todd Sucherman Lawrence Gowan Ricky Phillips Dennis
DeYoung John Panozzo John `` J.C. '' Curulewski Glen Burtnik Studio albums Styx ( 1972 ) Styx II ( 1973 ) The Serpent Is Rising ( 1973 ) Man of Miracles ( 1974
) Equinox ( 1975 ) Crystal Ball ( 1976 ) The Grand Illusion ( 1977 ) Pieces of Eight ( 1978 ) Cornerstone ( 1979 ) Paradise Theatre ( 1981 ) Kilroy Was Here (
1983 ) Edge of the Century ( 1990 ) Brave New World ( 1999 ) Cyclorama ( 2003 ) The Mission ( 2017 ) Live albums Caught in the Act ( 1984 ) Return to Paradise (
1997 ) Arch Allies : Live at Riverport ( 2000 ) Styx World : Live 2001 ( 2001 ) At the River 's Edge : Live in St.
</item 7>

<item 8>
Closing Time (album)
The album received little coverage the United Kingdom and elsewhere internationally , with its promotion being little more than a featured advert in the NME .
Closing Time did not chart upon its release although in 2000 , the album peaked at number 28 in the Irish Albums Chart . The album was certified Silver in the
United Kingdom in 2004 with shipments of over 60,000 copies and was later certified Gold in 2012 with shipments of over 100,000 copies . Influence ( edit ) Tim
Buckley was one of the first artists to be influenced by Waits , covering `` Martha '' the same year it was released Closing Time reached a wider audience
through cover versions of its songs by more successful artists and have since continued to have been covered . Later in 1973 , Tim Buckley released the album
Sefronia , with a cover of `` Martha , '' the first ever cover of a Waits song by a known artist . Buckley 's version was also included in the 1995 tribute
compilation Step Right Up : The Songs of Tom Waits .
</item 8>

<item 9>
Too Much Time on My Hands
References ( edit ) Jump up ^ `` Styx '' . Jump up ^ `` Jimmy Fallon & Paul Rudd recreate Styx Too Much Time On My Hands video - EW.com '' . Entertainment
Weekly 's EW.com . Jump up ^ `` Jimmy Fallon and Paul Rudd re-create Styx 's ' Too Much Time On My Hands ' video '' . UPI. 30 April 2016 . Jump up ^ Jimmy
Fallon & Paul Rudd Recreate Styx Music Video . 29 April 2016 -- via YouTube . Jump up ^ `` Watch Jimmy Fallon 's and Paul Rudd 's Remake of Styx 's ' Too Much
Time on My Hands ' Video '' . Ultimate Classic Rock . 30 April 2016 . Jump up ^ Danielle Henderson ( 30 April 2016 ) . `` Jimmy Fallon and Paul Rudd Gave Us the
Shot - For - Shot Styx Video Remake We Did n't Know We Needed '' . Esquire . Jump up ^ `` Jimmy Fallon Sings `` Too Much Time on My Hands '' - Styx `` . Styx .
</item 9>

<item 10>
Closing Time (album)
Retrieved July 26 , 2012 . Jump up ^ Two Suns ( CD / DVD ) -- Bat for Lashes at AllMusic . Retrieved July 26 , 2012 . Jump up ^ `` British album certifications
-- Tom Waits -- Closing Time '' . British Phonographic Industry . Retrieved July 27 , 2012 . Enter Closing Time in the search field and then press Enter .
Bibliography ( edit ) Hoskyns , Barney ( 2009 ) . Lowside of the Road : A Life of Tom Waits . Faber and Faber . ISBN 978 - 0 - 571 - 24503 - 1 . Humphries ,
Patrick ( 2007 ) . The Many Lives of Tom Waits . Omnibus Press . ISBN 978 - 1 - 84772 - 509 - 7 . Jacobs , Jay S. ( 2006 ) . Wild Years : The Music and Myth of
Tom Waits . ECW Press . ISBN 978 - 1 - 55022 - 716 - 1 .
</item 10>

<item 11>
Too Much Time on My Hands
You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Too_Much_Time_on_My_Hands&oldid=836493612 '' Categories :
1981 singles Styx ( band ) songs Songs written by Tommy Shaw A&M Records singles 1980 songs 1980s rock song stubs Hidden categories : Articles with hAudio
microformats All stub articles Talk Contents About Wikipedia Add links This page was last edited on 15 April 2018 , at 03 : 30 . About Wikipedia
</item 11>

<item 12>
Graph query row:
song: Too Much Time on My Hands
relationship: RELATED_TO
connected_entity: Tommy Shaw
</item 12>

<item 13>
Closing Time (album)
ANTI - . Retrieved March 6 , 2018 . Jump up ^ Hoskyns , pg. 87 ^ Jump up to : Hoskyns , pg. 49 ^ Jump up to : `` Tom Waits Closing Time , His first album on
Asylum Records '' . NME ( May 12 , 1973 ) . access - date = requires url = ( help ) Jump up ^ Hoskyns , pg. 89 -- 90 Jump up ^ Humphries , pg. 53 ^ Jump up to :
Sefronia -- Tim Buckley at AllMusic . Retrieved April 22 , 2011 . ^ Jump up to : Jacobs , pg. 318 ^ Jump up to : `` British Phonographic Industry -- Certified
awards search '' . British Phonographic Industry . Archived from the original on September 24 , 2009 . Retrieved July 27 , 2012 . N.B. User must define search
parameters and enter `` Tom Waits '' into the Search field , select `` Artist '' in the Search by field , and click Go .
</item 13>

<item 14>
Too Much Time on My Hands
Louis ( 2002 ) 21st Century Live ( 2003 ) One with Everything : Styx and the Contemporary Youth Orchestra ( 2006 ) The Grand Illusion / Pieces of Eight - Live (
2012 ) Live at the Orleans Arena , Las Vegas ( 2015 ) Compilations Best of Styx ( 1977 ) Lady ( 1980 ) Styx Classics Volume 15 ( 1987 ) Styx Radio - Made Hits
1975 - 1991 ( 1991 ) Greatest Hits ( 1992 ) Greatest Hits ( 1995 ) Styx Greatest Hits Part 2 ( 1996 ) The Best of Times : The Best of Styx ( 1997 ) Best of Styx
1973 - 1974 ( 1999 ) Extended Versions ( 2000 ) Singles Collection ( 2000 ) Styx Yesterday & Today ( 2001 ) 20th Century Masters ( 2002 ) Rockers ( 2003 ) Come
Sail Away -- The Styx Anthology ( 2004 ) The Complete Wooden Nickel Recordings ( 2005 ) Regeneration : Volume I & II ( 2011 & 2012 ) Cover albums
</item 14>

<item 15>
Closing Time (album)
Bawlers & Bastards Notable songs `` Ol ' ' 55 '' `` Tom Traubert 's Blues '' `` The Piano Has Been Drinking ( Not Me ) ( An Evening with Pete King ) '' ``
Somewhere '' `` Christmas Card from a Hooker in Minneapolis '' `` Romeo Is Bleeding '' `` Kentucky Avenue '' `` Heartattack and Vine '' `` Jersey Girl '' ``
Jockey Full of Bourbon '' `` Downtown Train '' `` Way Down in the Hole '' `` Young at Heart '' `` Bad as Me '' `` Back in the Crowd '' Tours Real Gone Tour The
Orphans Tour Glitter and Doom Tour Related articles Discography Kathleen Brennan Greg Cohen Bones Howe Rickie Lee Jones Marc Ribot Larry Taylor Chuck E. Weiss
Step Right Up : The Songs of Tom Waits New Coat of Paint Tom Waits for No One Portal : Rock music Commons : Tom Waits Retrieved from ``
https://en.wikipedia.org/w/index.
</item 15>

<item 16>
Too Much Time on My Hands
Planned '' ( 1981 ) `` Rockin ' the Paradise '' ( 1981 ) `` Snowblind '' ( 1981 ) `` Mr. Roboto '' ( 1983 ) `` Do n't Let It End '' ( 1983 ) `` High Time '' (
1983 ) `` Music Time '' / `` Heavy Metal Poisoning '' ( 1984 ) `` Love Is the Ritual '' ( 1990 ) `` Show Me the Way '' ( 1991 ) `` Love at First Sight '' ( 1991
) `` Paradise '' ( 1997 ) `` On My Way '' ( 1997 ) `` Waiting for Our Time '' ( 2003 ) `` I Am the Walrus '' ( 2003 ) `` Ca n't Stop Rockin ' '' ( 2009 ) ``
Gone Gone Gone '' ( 2017 ) Related articles Discography Book This 1980s rock song - related article is a stub . You can help Wikipedia by expanding it .
</item 16>

<item 17>
Closing Time (album)
`` Closing Time '' ( instrumental ) 4 : 20 Total length : 45 : 46 Personnel ( edit ) Musicians ( edit ) Tom Waits -- vocals , piano , guitar , harmonium ,
harpsichord , celeste Delbert Bennett -- trumpet Shep Cooke -- guitar , backing vocals on `` Old Shoes ( & Picture Postcards ) '' Peter Klimes -- guitar , pedal
steel guitar on `` Rosie '' Bill Plummer -- double bass John Seiter -- drums ; backing vocals on `` Ol ' 55 '' and `` Rosie '' Guest musicians ( edit ) Arni
Egilsson -- bass guitar on `` Closing Time '' ( Instrumental ) Jesse Ehrlich -- cello on `` Martha '' Tony Terran -- trumpet on `` Closing Time '' (
Instrumental ) Technical personnel ( edit ) Ed Caraeff -- photography Richie Moore -- additional engineering Cal Schenkel -- design , artwork Jerry Yester --
production , engineering Chart positions ( edit ) Chart ( 2000 ) Peak position Irish Albums Chart 29 Certifications ( edit ) Region Certification Certified
units / Sales United Kingdom ( BPI ) Gold 100,000 Summaries shipments figures based on certification alone References ( edit ) Jump up ^ `` Releases '' .
</item 17>

<item 18>
Closing Time (album)
The songs on Closing Time are often noted for their lyrical content and vary in form . `` Ol ' ' 55 '' narrates the story of a man riding `` lickety splitly ''
in a car and is often seen as a song about escapism , `` like his near - contemporary Bruce Springsteen . '' This theme is also present in `` Old Shoes '' which
narrates another story about `` a footloose young stud hitting the road and semi-sneering '' , particularly in lyrics such as `` your tears can not bind me
anymore '' and `` my heart was not born to be tamed . '' Other lyrics on the album are described as melancholic , particularly `` Lonely '' , `` I Hope That I
Do n't Fall in Love with You '' and `` Grapefruit Moon '' , which are `` both self - conscious and lacklustre . '' The intro to `` Midnight Lullaby '' borrows
lyrics from the English nursery rhyme `` Sing a Song of Sixpence '' . This form of song - writing became a lifelong habit of Waits following the writing of ``
Midnight Lullaby '' , in which he `` assembled lyrics from fragments of oral tradition . ''
</item 18>

<item 19>
Too Much Time on My Hands
) Regeneration : Volume I & II ( 2011 & 2012 ) Cover albums Big Bang Theory ( 2005 ) Songs `` Best Thing '' ( 1972 ) `` Lady '' ( 1973 ) `` You Need Love '' (
1975 ) `` Lorelei '' ( 1976 ) `` Mademoiselle '' ( 1976 ) `` Crystal Ball '' ( 1977 ) `` Come Sail Away '' ( 1977 ) `` Fooling Yourself ( The Angry Young Man )
'' ( 1978 ) `` Blue Collar Man ( Long Nights ) '' ( 1978 ) `` Sing for the Day '' ( 1979 ) `` Renegade ( 1979 ) `` Babe '' ( 1979 ) `` Why Me '' ( 1980 ) ``
Boat on the River ( 1980 ) `` Borrowed Time '' ( 1980 ) `` Lights '' ( 1980 ) `` First Time '' ( 1980 ) `` The Best of Times '' ( 1981 ) `` Too Much Time on My
Hands '' ( 1981 ) `` Nothing Ever Goes as Planned '' ( 1981 ) `` Rockin ' the Paradise '' ( 1981 ) ``
</item 19>

<item 20>
Closing Time (album)
Track listing ( edit ) All songs written and composed by Tom Waits . Side one No . Title Length 1 . `` Ol ' ' 55 '' 3 : 58 2 . `` I Hope That I Do n't Fall in
Love with You '' 3 : 54 3 . `` Virginia Avenue '' 3 : 10 4 . `` Old Shoes ( & Picture Postcards ) '' 3 : 40 5 . `` Midnight Lullaby '' 3 : 26 6 . `` Martha '' 4
: 30 Side two No . Title Length 7 . `` Rosie '' 4 : 03 8 . `` Lonely '' 3 : 12 9 . `` Ice Cream Man '' 3 : 05 10 . `` Little Trip to Heaven ( On the Wings of
Your Love ) '' 3 : 38 11 . `` Grapefruit Moon '' 4 : 50 12 .
</item 20>
=== END ITEM id=18da5cbe8b67f83c ===

=== ITEM id=83b8d9e1758e7135 ===
Gold sentences and facts:
Sentence 0: Alan Crosland (August 10, 1894 – July 16, 1936) was an American stage actor and film director.
  Fact 0.0: Alan Crosland was born on August 10, 1894.
  Fact 0.1: Alan Crosland died on July 16, 1936.
  Fact 0.2: Alan Crosland was an American stage actor.
  Fact 0.3: Alan Crosland was an American film director.
Sentence 1: Kurt Voss (born Kurt Christopher Peter Wössner) is an American film director, screenwriter and musician-songwriter.
  Fact 1.0: Kurt Voss was born Kurt Christopher Peter Wössner.
  Fact 1.1: Kurt Voss is an American film director.
  Fact 1.2: Kurt Voss is an American screenwriter.
  Fact 1.3: Kurt Voss is an American musician-songwriter.

Retrieved items:
<item 1>
Arthur Tedder, 1st Baron Tedder
After the war he served as Chief of the Air Staff, in which role he advocated increased recruiting in the face of many airmen leaving the service, doubled the
size of RAF Fighter Command and implemented arrangements for the Berlin Airlift in 1948.

 After the war he held senior positions in business and academia.
</item 1>

<item 2>
Allen Klein
Allen Klein (December 18, 1931 July 4, 2009) was an American businessman, music publisher, writers' representative, filmmaker and record label executive, most
noted for his tough persona and aggressive, innovative negotiation tactics, many of which established higher industry standards for compensating recording
artists.

 He founded ABKCO Music & Records Incorporated.

 Klein revolutionized the income potential of recording artists, who previously had been routinely victimized by onerous record company contracts.

 He first scored massive monetary and contractual windfalls for Buddy Knox and Jimmy Bowen, one-hit rockabillies of the late 1950s, then parlayed his early
successes into a position managing Sam Cooke, and eventually managed the Beatles and the Rolling Stones simultaneously, along with many other artists, becoming
one of the most powerful individuals in the music industry during his era.
</item 2>

<item 3>
Oswalt Kolle
Oswalt Kolle (2 October 1928, Kiel – 24 September 2010, Amsterdam) was a German sex educator, who became famous during the late 1960s and early 1970s for his
numerous pioneering books and films on human sexuality.

 His work was translated into all major languages, while his films found an audience of 140 million worldwide.

 In his 1997 book "Open to Both Sides" he came out as bisexual.

 He was awarded the Magnus Hirschfeld Medal in 2000.
</item 3>

<item 4>
Ulrich Walter
Prof. Dr. Ulrich Hans Walter (born February 9, 1954) is a German physicist/engineer and a former DFVLR astronaut.
</item 4>

<item 5>
Blitz Kids
The Blitz Kids were a group of young people who frequented the weekly Blitz club-night in Covent Garden, London in 1979-80, and are credited with launching the
New Romantic subcultural movement.

 It was Andrew Czezowski (Ex manager of The Damned) and Susan Carrington who went on to start The Roxy club with Barry Jones that introduced Steve Strange and
Rusty Egan to the Blitz in Covent Garden, which started the New Romantic Movement.

 Among the many attendees were Rusty Egan, Steve Strange, Boy George, Marilyn, Alice Temple, Perri Lister, Princess Julia, Philip Sallon, Carl Teper and Martin
Degville (later to be the frontman of Tony James' Sigue Sigue Sputnik).

 Crucially, the club lay between two art colleges (St Martin's School and Central School) and became a testbed for student fashion designers who set London
ablaze during the 1980s.
</item 5>

<item 6>
Walter Cunningham
Ronnie Walter Cunningham (born March 16, 1932), (Col, USMCR, Ret.)

, better known as Walter Cunningham, is a retired American astronaut.

 In 1968, he was a Lunar Module Pilot on the Apollo 7 mission.

 He was NASA's third civilian astronaut (after Neil Armstrong and Elliot See), and has also been a fighter pilot, physicist, entrepreneur, venture capitalist,
author of "The All-American Boys", lecturer, and host of the radio show "Lift-off to Logic".

 Walter Cunningham attended UCLA.
</item 6>

<item 7>
Richard W. Aldrich
Richard Warren Aldrich is an American neuroscientist who is currently the Karl Folkers Chair of Interdisciplinary Medical Research and Professor of Neurobiology
in the School of Biological Sciences at the University of Texas.

 Graduating from the University of Arizona with a BS in Biological Sciences (1975), Aldrich went on to earn a Ph. D. in Neuroscience from Stanford University
(1980).

 After completing a post-doctoral fellowship in physiology at Yale University under the direction of W. Knox Chandler and Charles F. Stevens, Aldrich was hired
to teach at Yale, instructing in the Department of Molecular Neurobiology.

 In 1985, Aldrich returned to Stanford to teach neurobiology and physiology, eventually serving as Chair of the Department of Molecular and Cellular Physiology
from 2001 to 2004.

 He was an Investigator in the Howard Hughes Medical Institute from 1990 until 2006.

 Aldrich's research has focused on the "molecular mechanisms of ion channel function and their role in electrical signaling."

 Aldrich has served as the President of the Society of General Physiologists and the Biophysical Society.
</item 7>

<item 8>
Vito Russo
Vito Russo (July 11, 1946 – November 7, 1990) was an American LGBT activist, film historian and author who is best remembered as the author of the book "The
Celluloid Closet" (1981, revised edition 1987).
</item 8>

<item 9>
Benjamin A. Rogge
Benjamin A. Rogge (June 18, 1920 – November 17, 1980) was an American economist, college administrator, and libertarian writer, speaker and foundation advisor.

 Rogge received an A.B. degree from Hastings College and an M.A. from the University of Nebraska Lincoln.

 Rogge received his PhD in economics from Northwestern.

 At Wabash College, Rogge taught in the summer Institute for Professional Development, in addition to his usual teaching in economics.

 Rogge co-authored an economics principles textbook with John Van Sickle.

 One strength of the text is the account that it gives of Joseph Schumpeter's process of creative destruction.

 Rogge helped organize a series of lectures by Milton Friedman at Wabash that were eventually developed into Friedman's "Capitalism and Freedom" book.

 Much later, Rogge participated in a brainstorming session for Friedman's Free to Choose television series.

 Liberty Fund was founded with money from Pierre Goodrich, who sought advice from Rogge during the Fund's early years.

 Rogge served for many years as a Liberty Fund trustee.
</item 9>

<item 10>
Kurt Voss
Kurt Voss (born Kurt Christopher Peter Wössner) is an American film director, screenwriter and musician-songwriter.

 Voss's credits include Will Smith's debut "Where The Day Takes You"; the Justin Theroux, Alyssa Milano and Ice T action film "Below Utopia"; actress Jaime
Pressly's debut feature "", and rock and roll related films including "Down and Out with the Dolls" and "Ghost on The Highway: A Portrait of Jeffrey Lee Pierce
and The Gun Club".
</item 10>

<item 11>
Al Ulmer
Alfred C. Ulmer, Jr. was born in Jacksonville, Florida in August 1916.

 He was of Swiss extraction on his father's side, his father having been born in Zurich.

 Ulmer graduated from Princeton University in 1939 and joined the United States Navy prior to the start of World War II, ultimately becoming a major head of
intelligence operations during World War II.

 He married Doris Gibson Bridges and had three sons (Alfred III, James and Nicolas) and a daughter (Marguerite).

 He received the Intelligence Medal of Merit when he retired from his position in 1962.

 Ulmer then went on to business and in the 1980s joined the Swiss banking firm Lombard Odier et Cie. in Geneva, later setting up Lombard Odier's operations in
Bermuda.

 He died on June 22, 2000 in Virginia Beach, Virginia.
</item 11>

<item 12>
Douglas Hill
Douglas Arthur Hill (6 April 1935 – 21 June 2007) was a Canadian science fiction author, editor and reviewer.

 He was born in Brandon, Manitoba, the son of a railroad engineer, and was raised in Prince Albert, Saskatchewan.

 An avid science fiction reader from an early age, he studied English at the University of Saskatchewan (where he earned an Honours B.A. in 1957) and at the
University of Toronto.

 He married fellow writer and U. of S. alumna Gail Robinson (writer) in 1958; they moved to Britain in 1959, where he worked as a freelance writer and editor
for Aldus Books.

 In 1967–1968 he served as Assistant Editor of the controversial "New Worlds" science fiction magazine under Michael Moorcock.
</item 12>

<item 13>
Luther Campbell
Luther Roderick Campbell (born December 22, 1960), also known as Luke Skyywalker and simply Luke, is an American record label owner, rap performer, promoter,
and actor.

 He is best known as a one-time member and leader of rap group 2 Live Crew, and star of his own short-lived show on VH1, "Luke's Parental Advisory".

 As a result of one of the group's songs, which used a parody of Roy Orbison's "Oh, Pretty Woman", Campbell was party to "Campbell v. Acuff-Rose Music, Inc.",
which was argued in front of the U.S. Supreme Court.
</item 13>

<item 14>
John Christiansen
John “Chris” Christiansen (May 1, 1923 － September 12, 1998) was the chief military test pilot for Lockheed California Company for over 30 years.

 He might be most known for having performed Lockheed S-3 Viking's maiden flight on January 21, 1972.

 His assignments also included the initial test flights of Lockheed P-3 Orion.

 Christiansen was born in Oslo, Norway in 1923 and became an American citizen in 1939.

 He later served in the U.S. Navy during World War II and the Korean Conflict.

 He began experimental flying for Lockheed Martin in 1953, and worked there until his retirement in 1984.

 He was a fellow at Society of Experimental Test Pilots.
</item 14>

<item 15>
Alan Crosland
Alan Crosland (August 10, 1894 – July 16, 1936) was an American stage actor and film director.
</item 15>

<item 16>
Adam Fox
Adam Fox (1883 – 1977), Canon, was the Dean of Divinity at Magdalen College, Oxford.

 He was one of the first members of the "Inklings", a literary group which also included C.S. Lewis and J.R.R. Tolkien.

 Between 1938 and 1942 he was Professor of Poetry.

 Later he became Canon of Westminster Abbey and he is buried there in Poet's Corner.

 He was also Warden (Headmaster) of the famous Radley College.
</item 16>

<item 17>
Kevin Brownlow
Kevin Brownlow (born 2 June 1938) is a British film historian, television documentary-maker, filmmaker, author, and film editor.

 Brownlow is best known for his work documenting the history of the silent era.

 Brownlow became interested in silent film at the age of eleven.

 This interest grew into a career spent documenting and restoring film.

 He has rescued many silent films and their history.

 His initiative in interviewing many largely forgotten, elderly film pioneers in the 1960s and 1970s preserved a legacy of early mass-entertainment cinema.

 Brownlow received an Academy Honorary Award at the 2nd Annual Governors Awards given by the Academy of Motion Picture Arts and Sciences on 13 November 2010.

 This was the first occasion on which an Academy Honorary Award was given to a film preservationist.
</item 17>

<item 18>
The text profiles military leaders across the U.S. and Allied services. James Winnefeld was U.S. vice chairman of the Joint Chiefs (2011–15); Matthew Ridgway
led airborne forces in WWII; Arthur Tedder and naval officers Arthur Power and Algernon Willis helped plan or execute Allied Mediterranean campaigns. Hal Moore
and Myron Diduryk served at Ia Drang. George Finch built the Air National Guard; Mark Mitchell earned the Distinguished Service Cross in Afghanistan. Other
</item 18>

<item 19>
Steve Alvord
Steven Lee Alvord (born October 2, 1964 in Bellingham, Washington) is a former professional American football defensive tackle and defensive end in the National
Football League and World League of American Football.

 In his four-year pro career he played for the St. Louis/Phoenix Cardinals of the NFL, and the Barcelona Dragons of the WLAF.

 Alvord played college football at Washington.

He has a cool daughter, happy birthday Katie.
</item 19>

<item 20>
Alan Young
Alan Young (born Angus Young; November 19, 1919 – May 19, 2016) was a British-born Canadian-American actor, voice actor, comedian and radio and television
host/personality who "TV Guide" called "The Charlie Chaplin of Television".

 He was best known for his role as naive Wilbur Post in the television comedy series "Mister Ed" (1961–1966).

 Young was also the voice of Disney's Scrooge McDuck for over thirty years, first in the Academy Award-nominated short film "Mickey's Christmas Carol" (1983)
and in various other films, TV series and video games until his death.

 During the 1940s and 1950s, he starred in his own variety/comedy sketch shows "The Alan Young Show" on radio and television, the latter gaining him two Emmy
Awards in 1951.

 He also appeared in a number of feature films, starting from 1946, including the 1960 film "The Time Machine" and from the 1980s gaining a new generation of
viewers appearing in numerous Walt Disney Productions films as both an actor and voice actor.
</item 20>
=== END ITEM id=83b8d9e1758e7135 ===

=== ITEM id=8243f8b9ed8a6e0e ===
Gold sentences and facts:
Sentence 0:  The title and cover are an homage to the Beatles album, 926 East McLemore Avenue being the address of the Stax Studios in Memphis, as Abbey Road was for EMI Studios in London, which was soon renamed Abbey Road Studios.
  Fact 0.0: The title and cover are an homage to the Beatles album Abbey Road.
  Fact 0.1: 926 East McLemore Avenue is the address of the Stax Studios in Memphis.
  Fact 0.2: Abbey Road was the address of EMI Studios in London.
  Fact 0.3: EMI Studios in London was soon renamed Abbey Road Studios.
Sentence 1:  This road is best known for the Abbey Road Studios and the 1969 album, "Abbey Road", by The Beatles.
  Fact 1.0: This road is best known for the Abbey Road Studios.
  Fact 1.1: This road is best known for the 1969 album Abbey Road by The Beatles.

Retrieved items:
<item 1>
Doughty Street
Doughty Street is a broad tree lined street in the Holborn district of the London Borough of Camden.

 The southern part is a continuation of the short John Street, which comes off Theobald's Road.

 The northern part crosses Guilford Street and ends at Mecklenburgh Square.

 The street is named after a landlord of the area at the time it was built, Henry Doughty.
</item 1>

<item 2>
Beatles (song)
"Beatles", written by Sven Olov Bagge and Claes Bure, was the song that, performed by Swedish dansband Forbes, won the Swedish Melodifestivalen 1977.

 The song's lyrics are about the popular 1960s British rock group the Beatles and include the phrase "Yeah, yeah, yeah" as an homage to the Beatles song "She
Loves You".

 Forbes took the song to the United Kingdom for the Eurovision Song Contest 1977, with Anders Berglund as conductor.

 The audience cheered at the song, not unexpectedly since the contest took place in the United Kingdom, but the jury had another opinion.

 The song finished last, with only two points, from West Germany.
</item 2>

<item 3>
West Street District
The West Street District is a historic district on West Street in Boston, Massachusetts, one of the city's "ladder districts" that runs between Tremont Street
and Washington Street in the Downtown Crossing commercial/retail area.

 The district includes four buildings located near the corner of Tremont and West Streets, all built in the early 20th century.

 The two buildings at 148-150 Tremont Street were once occupied by Chandler and Company, an exclusive department store.

 Number 148 is a Renaissance Revival structure built as an office building in 1912, and number 150 was built in 1903 to house the Oliver Ditson Company, a music
publisher.

 The Fabyan building at 26-30 West Street was designed by Coolidge, Shepley, Bulfinch & Abbott, and built in 1926.

 The Schraffts Building at 16-24 West Street was built in 1922, and housed a flagship candy store and restaurant for more than fifty years.
</item 3>

<item 4>
Basie on the Beatles
Basie on the Beatles is an album by pianist and bandleader Count Basie featuring performances recorded in late 1969 and released on the short-lived Happy Tiger
label.

 It was Basie's second album of Beatles' compositions following 1966's "Basie's Beatle Bag" and featured liner notes by Ringo Starr.
</item 4>

<item 5>
Come Together
"Come Together" is a song by the Beatles written primarily by John Lennon and credited to Lennon–McCartney.

 The song is the opening track on the album "Abbey Road" and was also released as a single coupled with "Something".

 The song reached the top of the charts in the United States and peaked at No. 4 in the United Kingdom.
</item 5>

<item 6>
2120 South Michigan Ave.
2120 South Michigan Ave. is the fifteenth studio album by George Thorogood and the Destroyers.

 It was released on June 14, 2011 on the Capitol Records label.

 The album peaked at #2 on the "Billboard" Top Blues Albums chart.

 The title refers to the address of the offices and recording studios of Chess Records in Chicago.

 The album contains ten covers of songs recorded on Chess Records by artists such as Chuck Berry, Bo Diddley, Willie Dixon, and Muddy Waters; plus a cover of
The Rolling Stones' instrumental "2120 South Michigan Avenue" and two original songs about Chess Records artists.

 Capitol Records approached Thorogood with the idea for the album and selected most of the songs.

 Buddy Guy and Charlie Musselwhite perform on the album, although their work was added after primary recording was complete.
</item 6>

<item 7>
Westminster
Westminster ( ) is an area of central London within the City of Westminster, part of the West End, on the north bank of the River Thames.

 Westminster's concentration of visitor attractions and historic landmarks, one of the highest in London, includes the Palace of Westminster, Buckingham Palace,
Westminster Abbey and Westminster Cathedral.
</item 7>

<item 8>
List of roads named after Mahatma Gandhi
Mahatma Gandhi Road which is also used in its abbreviated form as M. G. Road, named after Mahatma Gandhi.

 M. G. Road is one of the most frequently used road names in India, Agra having two of them.

 Several other Indian cities have a road by this name.

 In 2010, attempts were made to rename Hillcroft Avenue in Houston, Texas to Mahatma Gandhi Avenue but the proponents were unable to secure signatures from 75%
of the property owners.

 As a result, the group settled for renaming the areas around Hillcroft Avenue to Mahatma Gandhi district.

 In Kolkata, Central Road was renamed Harrison Road in 1892 after Sir Henry Leland Harrison, then the chairman of Calcutta Corporation.

 It has recently been renamed yet again to Mahatma Gandhi Road.

 In many cities in South India, Mahatma Gandhi Road is popularly known by other names.

 In Chennai, it is known as Nungambakkam High Road.

 In Coimbatore, Mahatma Gandhi Road is popularly known by Avarampalayam Road.
</item 8>

<item 9>
Temple Bar, London
The term "Temple Bar" strictly refers to a notional bar or barrier across the route, but is commonly used to refer to the 17th-century ornamental Baroque arched
gateway designed by Christopher Wren which spanned the road until its removal in 1878.

 Wren's arch was preserved and was re-erected in 2004 in the City, in Paternoster Square next to St Paul's Cathedral.
</item 9>

<item 10>
Nashville Terminal Subdivision
There are two crossings near each other, Williams Ave and Nesbitt Lane at Amqui.

 From here the Terminal goes south about 2 miles to the Nashville National Cemetery to the first major location, known as Ekin, 000179, where there is a cross
over track from number 1 to number 2 track (left to right track).

 There is also the first EDD (Defect Detector) at 000179.1.

 Few more miles southward, the next major location appears.

 At 000181.0, Maplewood is a major location for the Terminal.

 From here the regular Terminal goes south to swap crews at Kayne Ave, and the right side, Radnor Cutoff, detours the city and gives yard departures and
arrivals direct access to and from Radnor yard to cities like Louisville and Chicago.

 The Cutoff runs from Maplewood to Shelby Park double track.

 From Shebly the track converges into one to pass the historic Shelby bridge, then it opens back to double track.

 From there, the cutoff hits the Intermediates at 0BA187.0 known as Chicken Pike.
</item 10>

<item 11>
Westminster St Margaret and St John
St Margaret was an ancient parish in the City and Liberty of Westminster and the county of Middlesex.

 It included the core of modern Westminster, including the Palace of Westminster and the area around, but not including Westminster Abbey.

 In 1727 it was divided into St Margaret's and St John's, to coincide with the building of the Church of St John the Evangelist, constructed by the Commission
for Building Fifty New Churches in Smith Square to meet the demands of the growing population, but there continued to be a single vestry for the parishes of St
Margaret and St John.

 This was reformed in 1855 by the Metropolis Management Act, and the two parishes formed the Westminster District until 1887.

 In 1889 St Margaret and St John became part of the County of London.

 The vestry was abolished in 1900, to be replaced by Westminster City Council, but St Margaret and St John continued to have a nominal existence until 1922.
</item 11>

<item 12>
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
</item 12>

<item 13>
Nashville Terminal Subdivision
From here, the main continues south until the CR Cumberland River Swingbridge, where the main converges into a single track shortly to cross the bridge.

 At this point, trains had been running at track speed of around 40.

 From the drawbridge into town, speed is reduced to around 10.

 After the bridge is passed, the main returns to double track in downtown.

 On the #1 track about a half a mile south, another connecting track is present.

 This is the Wye track that connects the main with the Bruceton side, while rarely used for mainline trains, locals and river jobs use it.

 The location is known as 8th Avenue or 8th Avenue Wye.

 The main then runs down to Kayne Ave, the central hotbed of all Nashville thru traffic.

 The Memphis, Tennessee Ex-L&N Bruceton Subdivision meets with the Terminal.

 The Bruceton Sub begins at Church Street at 00N0.0.

 The line then runs single track until 00N0.7 "11th Avenue" where it turns into double track and also meets the aforementioned, Wye track.
</item 13>

<item 14>
McLemore Avenue
McLemore Avenue is a 1970 album by Booker T. & the M.G.s, consisting entirely of mostly instrumental covers of songs from the Beatles' album "Abbey Road"
(released only months earlier, in September 1969).

 The title and cover are an homage to the Beatles album, 926 East McLemore Avenue being the address of the Stax Studios in Memphis, as Abbey Road was for EMI
Studios in London, which was soon renamed Abbey Road Studios.
</item 14>

<item 15>
City of Westminster Magistrates' Court
The City of Westminster Magistrates' Court was a magistrates' court located at 70 Horseferry Road, in the City of Westminster, London.

 It was originally called Horseferry Road Magistrates' Court, after the road in which it was sited.

 However, it was renamed in July 2006 following the closure of Bow Street Magistrates' Court.

 It served as the court where the Chief Magistrate of England and Wales sat, and all extradition and terrorism-related cases passed through the court.

 The court closed permanently on 22 September 2011, and was replaced on 27 September 2011 with Westminster Magistrates' Court, built on the site of Marylebone
Magistrates' Court at 181 Marylebone Road.
</item 15>

<item 16>
Bogle-L'Ouverture Publications
Bogle-L’Ouverture Publications (BLP) is a radical London-based publishing company founded in 1968 by Guyanese activists Jessica Huntley (23 February 1927 – 13
October 2013) and Eric Huntley (born 25 September 1929).

 Named in honour of two outstanding liberation fighters in Caribbean history, Toussaint L'Ouverture and Paul Bogle, the company began operating during a period
in the UK when "books by Black authors or written with a sympathetic view of Black people’s history and culture were rare in mainstream bookshops in the UK."

 Alongside New Beacon Books (founded in 1966) and Allison & Busby (founded in 1967), BLP was one of the first black-owned independent publishing companies in
the UK.

 BLP has been described as "a small, unorthodox, self-financing venture that brought a radical perspective to non-fiction, fiction, poetry and children's
books."
</item 16>

<item 17>
Greenwich Avenue
Greenwich Avenue, formerly Greenwich Lane, is a southeast-northwest avenue located in the Greenwich Village neighborhood of Manhattan, New York City.

 It extends from the intersection of 6th Avenue and 8th Street at its southeast end to its northwestern end at 8th Avenue between 14th Street and 13th Street.

 It is sometimes confused with Greenwich Street.

 Construction of West Village Park, bounded by Greenwich Avenue, 7th Avenue, and 12th Street, began in 2016.
</item 17>

<item 18>
Stax Museum of American Soul Music
The Stax Museum of American Soul Music is a museum located in Memphis, Tennessee, at 926 East McLemore Avenue, the former location of Stax Records.

 It is operated by Soulsville USA, which also operates the adjacent Stax Music Academy.
</item 18>

<item 19>
Westminster tube station
Westminster is a London Underground station in the City of Westminster.

 It is served by the Circle, District and Jubilee lines.

 On the Circle and District lines, the station is between St. James's Park and Embankment, and on the Jubilee line it is between Green Park and Waterloo.

 It is in Travelcard Zone 1.

 The station is located at the corner of Bridge Street and Victoria Embankment and is close to the Houses of Parliament, Westminster Abbey, Parliament Square,
Whitehall, Westminster Bridge, and the London Eye.

 Also close by are Downing Street, the Cenotaph, Westminster Millennium Pier, the Treasury, the Foreign and Commonwealth Office, and the Supreme Court.
</item 19>

<item 20>
Abbey Road, London
Abbey Road is a thoroughfare in the borough of Camden and the City of Westminster in London, running roughly northwest to southeast through St. John's Wood,
near Lord's Cricket Ground.

 It is part of the B507 road.

 This road is best known for the Abbey Road Studios and the 1969 album, "Abbey Road", by The Beatles.
</item 20>
=== END ITEM id=8243f8b9ed8a6e0e ===

=== ITEM id=a5525d010a3156c3 ===
Gold sentences and facts:
Sentence 0: Superfecundation is the fertilization of two or more ova from the same cycle by sperm from separate acts of sexual intercourse , which can lead to twin babies from two separate biological fathers . The term superfecundation is derived from fecund , meaning the ability to produce offspring . Heteropaternal superfecundation refers to the fertilization of two separate ova by two different fathers . Homopaternal superfecundation refers to the fertilization of two separate ova from the same father , leading to fraternal twins . While heteropaternal superfecundation is referred to as a form of atypical twinning , genetically , the twins are half siblings . Superfecundation , while rare , can occur through either separate occurrences of sexual intercourse or through artificial insemination .
  Fact 0.0: Superfecundation is the fertilization of two or more ova from the same cycle by sperm from separate acts of sexual intercourse.
  Fact 0.1: Superfecundation can lead to twin babies from two separate biological fathers.
  Fact 0.2: The term superfecundation is derived from fecund.
  Fact 0.3: Fecund means the ability to produce offspring.
  Fact 0.4: Heteropaternal superfecundation refers to the fertilization of two separate ova by two different fathers.
  Fact 0.5: Homopaternal superfecundation refers to the fertilization of two separate ova from the same father.
  Fact 0.6: Homopaternal superfecundation leads to fraternal twins.
  Fact 0.7: Heteropaternal superfecundation is referred to as a form of atypical twinning.
  Fact 0.8: Genetically, the twins from heteropaternal superfecundation are half siblings.
  Fact 0.9: Superfecundation is rare.
  Fact 0.10: Superfecundation can occur through separate occurrences of sexual intercourse.
  Fact 0.11: Superfecundation can occur through artificial insemination.

Retrieved items:
<item 1>
Superfecundation
PMID 8064269 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Superfecundation&oldid=818981440 '' Categories : Reproduction Twin Triplets Multiple
births Free sex Sibling Hidden categories : Articles needing more detailed references All articles with dead external links Articles with dead external links
from June 2017 Articles needing additional references from May 2009 All articles needing additional references Talk Contents About Wikipedia Deutsch فارسی
Français Nederlands Polski Português Русский Slovenčina Edit links This page was last edited on 6 January 2018 , at 18 : 28 . About Wikipedia
</item 1>

<item 2>
Human fertilization
In a reference group representing all women , the 95 % prediction interval of the LMP - to - ovulation is 8.2 to 20.5 days . The average time to birth has been
estimated to be 268 days ( 38 weeks and two days ) from ovulation , with a standard deviation of 10 days or coefficient of variation of 3.7 % . Fertilization
age is sometimes used postnatally ( after birth ) as well to estimate various risk factors . For example , it is a better predictor than postnatal age for risk
of intraventricular hemorrhage in premature babies treated with extracorporeal membrane oxygenation . Diseases ( edit ) Various disorders can arise from defects
in the fertilization process . Polyspermy results from multiple sperm fertilizing an egg . However , some researchers have found that in rare pairs of fraternal
twins , their origin might have been from the fertilization of one egg cell from the mother and eight sperm cells from the father . This possibility has been
investigated by computer simulations of the fertilization process .
</item 2>

<item 3>
Human fertilization
This possibility has been investigated by computer simulations of the fertilization process . See also ( edit ) Spontaneous conception , the unassisted
conception of a subsequent child after prior use of assisted reproductive technology References ( edit ) Jump up ^ Garrison , Fielding . An Introduction to the
History of Medicine , pages 566 - 567 ( Saunders 1921 ) . Jump up ^ `` Archived copy '' . Archived from the original on 2011 - 12 - 22 . Retrieved 2016 - 01 -
24 . Jump up ^ http://www.americanpregnancy.org/preventingpregnancy/pregnancyfaqmyths.html Jump up ^ Lawyers Guide to Forensic Medicine SBN 978 - 1 - 85941 -
159 - 9 By Bernard Knight - Page 188 `` Pregnancy is well known to occur from such external ejaculation ... '' Jump up ^ `` Fertilization of the Ovum '' . Gray
's Anatomy . Retrieved 2010 - 10 - 16 . Jump up ^ `` Fertilization '' . Retrieved 28 July 2010 .
</item 3>

<item 4>
Superfecundation
This led to the discovery that the twins had different fathers . In 1982 , twins who were born with two different skin colors were discovered to be conceived as
a result of heteropaternal superfecundation . In 2001 , a case of spontaneous monopaternal superfecundation was reported after a woman undergoing IVF treatments
gave birth to quintuplets after only two embryos were implanted . Genetic testing supported that the twinning was not a result of the embryos splitting , and
that all five boys shared the same father . In 2016 , an IVF - implanted surrogate mother gave birth to two children : one genetically unrelated child from an
implanted embryo , and a biological child from her own egg and her husband 's sperm . See also ( edit ) Castor and Pollux , said to be twins having different
fathers Chimera ( genetics ) Mixed twins Polyspermy References ( edit ) Jump up ^ Worland , Justin ( May 8 , 2015 ) . `` The Science of How Women Can Have Twins
With 2 Different Fathers '' . Time . Retrieved March 23 , 2017 .
</item 4>

<item 5>
Superfecundation
Superfecundation - wikipedia Superfecundation Jump to : navigation , search This article needs additional citations for verification . Please help improve this
article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2009 ) ( Learn how and when to remove this template
message ) Superfecundation is the fertilization of two or more ova from the same cycle by sperm from separate acts of sexual intercourse , which can lead to
twin babies from two separate biological fathers . The term superfecundation is derived from fecund , meaning the ability to produce offspring . Heteropaternal
superfecundation refers to the fertilization of two separate ova by two different fathers . Homopaternal superfecundation refers to the fertilization of two
separate ova from the same father , leading to fraternal twins . While heteropaternal superfecundation is referred to as a form of atypical twinning ,
genetically , the twins are half siblings . Superfecundation , while rare , can occur through either separate occurrences of sexual intercourse or through
artificial insemination .
</item 5>

<item 6>
Superfecundation
Fertility and Sterility. 76 ( 3 ) : 621 -- 3 . doi : 10.1016 / S0015 - 0282 ( 01 ) 01976 - 8 . PMID 11532493 . Jump up ^ Susan Scutti ( November 3 , 2017 ) . ``
Surrogate mom delivers two babies , one her own '' . CNN . Further reading ( edit ) `` Doctors Discover Dallas Twins Have Two Different Dads '' , Fox News , Sky
News , 2009 Lu , H.L. ; Wang , C.X. ; Wu , F.Q. ; Li , J.J. ( 1994 ) . `` Paternity identification in twins with different fathers '' . Journal of forensic
sciences . 39 ( 4 ) : 1100 -- 2 . PMID 8064269 .
</item 6>

<item 7>
Superfecundation
Time . Retrieved March 23 , 2017 . Jump up ^ `` Public Education Pamphlets '' . sogc.org . ^ Jump up to : Ambach , E ; Parson , W ; Brezinka , C ( 2000 ) . ``
Superfecundation and dual paternity in a twin pregnancy ending with placental abruption '' . Journal of forensic sciences . 45 ( 1 ) : 181 -- 3 . PMID 10641935
. ^ Jump up to : McNamara , Helen C. ; Kane , Stefan C. ; Craig , Jeffrey M. ; Short , Roger V. ; Umstad , Mark P. ( 2016 ) . `` A review of the mechanisms and
evidence for typical and atypical twinning '' . American Journal of Obstetrics and Gynecology. 214 ( 2 ) : 172 -- 91 . doi : 10.1016 / j. ajog. 2015.10. 930 .
PMID 26548710 . Jump up ^ Wenk , R.E.
</item 7>

<item 8>
Superfecundation
PMID 26548710 . Jump up ^ Wenk , R.E. ; Houtz , T ; Brooks , M ; Chiafari , F.A. ( 1992 ) . `` How frequent is heteropaternal superfecundation ? '' . Acta
geneticae medicae et gemellologiae. 41 ( 1 ) : 43 -- 7 . PMID 1488855 .
</item 8>

<item 9>
Superfecundation
This is known as superfetation . Heteropaternal superfecundation in mammals ( edit ) Heteropaternal superfecundation is common in animals such as cats and dogs
. Stray dogs can produce litters in which every puppy has a different sire . Though rare in humans , cases have been documented . In one study on humans , the
frequency was 2.4 % among dizygotic twins whose parents had been involved in paternity suits . Cases involving superfecundation ( edit ) Koen and Teun Stuart ,
Dutch boys who were the result of in vitro fertilization ( IVF ) . In a mixup at the laboratory , equipment had been used twice , causing another man 's sperm
to be mixed with the intended father 's . In 1995 , a young woman gave birth to diamniotic monochorionic twins , who were originally assumed to be monozygotic
twins until a paternity suit led to a DNA test . This led to the discovery that the twins had different fathers .
</item 9>

<item 10>
Superfecundation
PMID 1488855 . Jump up ^ Fierro , Pamela Prindle ( January 5 , 2016 ) , `` Heteropaternal Superfecundation - Twins with Different Fathers '' , About.com ,
archived from the original on April 4 , 2016 Jump up ^
https://www.scopus.com/record/display.uri?eid=2-s2.0-0020008620&origin=inward&txGid=F6227767DB3CDB724EA92EFC60A5A985.wsnAw8kcdt7IPYLO0V48gA%3a2 Jump up ^
Amsalem , Hagai ; Tsvieli , Rimona ; Zentner , Bat Sheva ; Yagel , Simcha ; Mitrani - Rosenbaum , Stella ; Hurwitz , Arye ( 2001 ) . `` Monopaternal
superfecundation of quintuplets after transfer of two embryos in an in vitro fertilization cycle '' . Fertility and Sterility. 76 ( 3 ) : 621 -- 3 .
</item 10>
=== END ITEM id=a5525d010a3156c3 ===

=== ITEM id=c0d71e9560133d31 ===
Gold sentences and facts:
Sentence 0: Vaugier appeared in Need for Speed : Carbon as Nikki . She is the girlfriend of the antagonist in the game ( love interest of the protagonist ) .
  Fact 0.0: Vaugier appeared in Need for Speed: Carbon as Nikki.
  Fact 0.1: Nikki is the girlfriend of the antagonist in Need for Speed: Carbon.
  Fact 0.2: Nikki is the love interest of the protagonist in Need for Speed: Carbon.
Sentence 1: Year Title Role Notes 2006 Need for Speed : Carbon Nikki Voice , Mo - Cap , & Likeness 2015 Dying Light Jade Mo - Cap 2015 Hellraid Maine , The Female Kin Voice
  Fact 1.0: The filmography table lists a 2006 role as Nikki in Need for Speed: Carbon, with notes Voice, Mo-Cap, & Likeness.
  Fact 1.1: The filmography table lists a 2015 role as Jade in Dying Light, with notes Mo-Cap.
  Fact 1.2: The filmography table lists a 2015 role as Maine, The Female Kin in Hellraid, with notes Voice.

Retrieved items:
<item 1>
Deadpool 2
`` ' Deadpool 2 ' Stunt Crash Victim ID 'd As First African - American Female Pro Road Racer ; Director & Fox `` Deeply Saddened '' -- Update `` . Deadline.com
. Archived from the original on August 15 , 2017 . Retrieved August 15 , 2017 . ^ Jump up to : Patten , Dominic ; Busch , Anita ( August 15 , 2017 ) . `` '
Deadpool 2 ' To Start Production 48 Hours After Stunt Driver Killed '' . Deadline.com . Archived from the original on August 16 , 2017 . Retrieved August 16 ,
2017 . Jump up ^ Johnson , Scott ( August 16 , 2017 ) . `` ' Deadpool 2 ' Motorcycle Death Leaves Stunt Community Asking Tough Questions '' . Deadline.com .
Archived from the original on August 17 , 2017 . Retrieved August 17 , 2017 . Jump up ^ Reynolds , Ryan ( @ VancityReynolds ) ( August 1 , 2017 ) .
</item 1>

<item 2>
The Divergent Series
Cast ( edit ) On March 11 , 2013 , it was announced that the roles of Tori , Christina , and Caleb had gone to Maggie Q , Zoë Kravitz , and Ansel Elgort ,
respectively . Ray Stevenson , Jai Courtney and Aaron Eckhart were announced to be in talks to join the cast on March 15 , 2013 , Stevenson and Courtney joined
the cast as Marcus Eaton and Eric , respectively . That same day , Miles Teller was cast as Peter . The studio 's announcement included a bit of casting news :
Mekhi Phifer will play Dauntless leader Max . Kate Winslet was announced to be in talks on January 24 , 2013 . Later it was confirmed that she would portray
Jeanine Matthews . Talking about playing the negative character for the first time , Winslet said , `` I 'm no idiot . The idea went through my head that I have
never played a baddie before , I was almost kind of surprised . '' Since Winslet joined the filming late , she used that distance from her co-stars to appear
aloof on the first day of her shoot .
</item 2>

<item 3>
Krysten Ritter
Ritter described her character Carol , Lily 's sister , as `` the outcast '' , and `` an ' 80s Sunset Strip rocker '' to Access Hollywood . The series was not
picked up by the network for the 2009 -- 10 season . Ritter co-starred as Jane Margolis on the second season of AMC 's drama series Breaking Bad , and starred
in the film How to Make Love to a Woman ( 2009 ) , based on a best - selling book by adult film star Jenna Jameson . She also co-starred with Jason Behr in the
independent film The Last International Playboy ( 2009 ) , as Ozzy , a drug addict . Ritter sold a television pilot that she wrote based on her experiences as a
model , named Model Camp . She appeared in the comedy web series Woke Up Dead in 2009 , playing Cassie alongside Jon Heder as Drex . In 2010 , Ritter starred in
the television series Gravity alongside Ivan Sergei , Ving Rhames , and Rachel Hunter , playing the sharp and quirky Lily . The Starz comedy - drama centers on
a group of out - patient suicide survivors .
</item 3>

<item 4>
Deadpool 2
Harris was not wearing a helmet because the character she was portraying , Domino , does not wear one in the scene , and there had not been time since she
joined the film to create one for her to fit underneath the Domino wig . She had two full days of rehearsing the stunt as well as five more attempts on the day
of the accident . Veteran stunt double Melissa Stubbs had been available and willing to do the stunt , but the inexperienced Harris was preferred due to her
skin color being a match for Beetz . This decision was criticized by multiple stunt professionals , with many noting that Harris ' experiences racing
motorcycles did not necessarily qualify her as an able stunt performer . Production on the film was shut down immediately after the incident , but resumed two
days later . With this news also came reports that the film 's crew were `` enduring very long hours '' and were `` exhausted by the schedule '' , with a member
of the studio confirming that some days had gone beyond the scheduled 12 -- 13 hours filming , up to 15 -- plus hours .
</item 4>

<item 5>
Emmanuelle Vaugier
She has an older brother , Jason Vaugier . Career ( edit ) Television ( edit ) Vaugier played the role of young , upstart model Maria Alcobar in a 1996 episode
of Highlander : The Series . In 2004 , she played Lindsey Kellogg on the short - lived Fox Television series North Shore . She has also had guest - star spots
on Veronica Mars , Supernatural , The Outer Limits , Higher Ground , Andromeda , and Charmed . She also appeared in the Emmy Award nominated miniseries The
Beach Boys : An American Family where she portrayed Mike Love 's wife , Suzanne . Vaugier also completed a starring role in MOW Veiled Truth for the Lifetime
Network . She is also known for her role during the first two seasons of One Tree Hill , as Nicki , Jake 's ( Bryan Greenberg ) ex-girlfriend and mother to
their child , Jenny . From 2005 - 2015 , Vaugier guest starred in Twelve episodes of CBS 's hit sitcom Two and a Half Men as Mia , a ballet teacher with whom
Charlie Harper fell in love and almost married .
</item 5>

<item 6>
Deadpool 2
Director David Leitch called the dynamic between Cable and Deadpool `` sort of classic buddy - cop fare '' , and compared them to the characters portrayed by
Nick Nolte and Eddie Murphy , respectively , in 48 Hrs. ( 1982 ) . Brolin signed a four - film deal to play the character , and described his appearance here as
just the introduction for the character , with `` three more movies to reveal more . '' Morena Baccarin as Vanessa : An escort and Wilson 's fiancée . Julian
Dennison as Russell : A young mutant being hunted by Cable . Dennison was the only actor that the creative team considered for the role , with Russell `` sort
of a tailor - made character '' for the actor . Zazie Beetz as Neena Thurman / Domino : A mercenary with the mutant ability to manipulate luck , who joins
Deadpool 's X-Force team . Leitch described the film 's version of the character as Beetz ' own `` real fun interesting take '' .
</item 6>

<item 7>
The Divergent Series
`` I wanted to break it and say , ' It 's OK , I 'm really fun . I promise . ' But I thought , just for today , I 'd let them think that I am a complete bitch .
'' On March 25 , 2013 , Ben Lamb was cast as Edward , Ben Lloyd - Hughes as Will , and Christian Madsen as Al . In April 2013 , Ashley Judd and Tony Goldwyn
joined the cast as Natalie and Andrew Prior , Beatrice 's parents . In 2014 , the cast for the second film was announced . On May 12 , 2014 , it was announced
that Octavia Spencer joined the cast as Amity representative Johanna Reyes . Late May 2014 , Suki Waterhouse and Jonny Weston were cast as Marlene and Edgar
respectively . Early June 2014 , Stephanie Leigh Schlund announced that she was cast in the film as a member of the Amity , and Naomi Watts and Daniel Dae Kim
joined the cast as Evelyn Johnson and Jack Kang . On June 9 , 2014 , Rosa Salazar joined the cast as Lynn .
</item 7>

<item 8>
Krysten Ritter
The The Last International Playboy Ozzy 2008 27 Dresses Gina the goth 2008 What Happens in Vegas Kelly 2009 Glock Beretta Short film 2009 Confessions of a
Shopaholic Suze Cleath - Stuart She 's Out of My League Patty How to Make Love to a Woman Lauren 2011 Killing Bono Gloria 2011 Life Happens Kim Also writer and
co-producer 2011 Margaret Shopgirl 2012 BuzzKill Nicole 2012 Vamps Stacy Daimen 2012 Refuge Amy 2014 Listen Up Philip Melanie 2014 Veronica Mars Gia Goodman
2014 Asthma Ruby 2014 Search Party Christy 2014 Big Eyes DeAnn 2017 Hero , The The Hero Lucy Television ( edit ) Year Title Role Notes Whoopi Brynn Episode : ``
The Squatters '' One Life to Live Kay 4 episodes Law & Order Tracy Warren Episode : `` Everybody Loves Raimondo 's '' Tanner on Tanner Saleswoman 2 episodes
2005 Jonny Zero Quinn Episode : `` Pilot '' 2005 -- 2006 Veronica Mars Gia Goodman Recurring role ; 8 episodes 2006 Bedford Diaries ,
</item 8>

<item 9>
Emmanuelle Vaugier
She appeared in the film 40 Days and 40 Nights , which starred Josh Hartnett . She had starring roles in Suddenly Naked , in which she plays a Latin pop
sensation ; the TV - movie Mindstorm , a science - fiction thriller ; and Ripper , a psychological thriller about students who mysteriously disappear after
enrolling in a class about serial killers . She stars also in the sequel to Mirrors , which is directed by Victor Garcia . Maxim magazine featured her on the
cover of the February 2006 issue in the United States . Three months later , she landed spot # 31 on their annual Hot 100 list . Games ( edit ) Vaugier appeared
in Need for Speed : Carbon as Nikki . She is the girlfriend of the antagonist in the game ( love interest of the protagonist ) .
</item 9>

<item 10>
Emmanuelle Vaugier
Stine 's The Haunting Hour Abigail Episode 1.06 : `` The Red Dress '' 2011 Killer Mountain Kate TV movie 2012 It 's Christmas , Carol ! Carol Huffman TV movie
2013 The Mentalist Melissa Enfield Episode 5.16 : `` There Will Be Blood '' 2013 Clara 's Deadly Secret Helen TV movie 2013 Hidden Away Alexandra Cole /
Stephanie Bennett TV movie 2015 My Stepdaughter Jill TV movie 2015 Mistresses Niko Recurring role ; 6 episodes 2016 Love In Paradise Heather Twain TV movie 2016
Stranger in the House Jade TV movie 2016 His Double Life Linda TV movie 2016 Love in the Vineyard ( Heart Felt ) Molly TV movie 2017 Rogue Regan Recurring role
; 7 episodes 2017 Washed Away Gabrielle Video Games ( edit ) Year Title Role Notes 2006 Need for Speed : Carbon Nikki Voice , Mo - Cap , & Likeness 2015 Dying
Light Jade Mo - Cap 2015 Hellraid Maine , The Female Kin Voice References ( edit ) Jump up ^ `` Archived copy '' .
</item 10>
=== END ITEM id=c0d71e9560133d31 ===
