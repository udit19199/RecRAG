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

=== ITEM id=cbe3f2c6e70de400 ===
Gold sentences and facts:
Sentence 0: In August 2015 , the series was reinvented as Most Wanted and received a pilot order from ABC . The cast was filled out in early 2016 , and production was completed by late March . The episode was co-produced by ABC Studios and Marvel Television . In May 2016 , ABC announced that it would not pick up the pilot to series , and would look to develop other series with Marvel instead .
  Fact 0.0: In August 2015, the series was reinvented as Most Wanted.
  Fact 0.1: The series Most Wanted received a pilot order from ABC in August 2015.
  Fact 0.2: The cast was filled out in early 2016.
  Fact 0.3: Production was completed by late March.
  Fact 0.4: The episode was co-produced by ABC Studios and Marvel Television.
  Fact 0.5: In May 2016, ABC announced that it would not pick up the pilot to series.
  Fact 0.6: In May 2016, ABC announced that it would look to develop other series with Marvel instead.

Retrieved items:
<item 1>
Most Wanted (TV pilot)
Most Wanted ( TV pilot ) - wikipedia Most Wanted ( TV pilot ) Jump to : navigation , search Most Wanted Genre Action / Adventure Science fiction Superhero Drama
Created by Jeffrey Bell Paul Zbyszewski Based on Mockingbird by Gerry Conway Barry Smith Lance Hunter by Gary Friedrich Herb Trimpe Starring Adrianne Palicki
Nick Blood Delroy Lindo Fernanda Andrade Oded Fehr Country of origin United States Original language ( s ) English Production Executive producer ( s ) Jeffrey
Bell Paul Zbyszewski Jeph Loeb Jim Chory Production company ( s ) ABC Studios Marvel Television Distributor Disney -- ABC Domestic Television Release Original
network ABC Picture format 720p ( HDTV ) Audio format 5.1 surround sound Chronology Related shows Marvel 's Agents of S.H.I.E.L.D. Marvel Cinematic Universe
television series Marvel 's Most Wanted , or simply Most Wanted , is an unaired American television pilot based on the Marvel Comics characters Bobbi Morse and
Lance Hunter .
</item 1>

<item 2>
Most Wanted (TV pilot)
Retrieved August 9 , 2016 . External links ( edit ) Marvel 's Most Wanted on IMDb Marvel Cinematic Universe Feature films Phase One Iron Man The Incredible Hulk
Iron Man 2 Thor Captain America : The First Avenger The Avengers accolades Phase Two Iron Man 3 Thor : The Dark World Captain America : The Winter Soldier
Guardians of the Galaxy Avengers : Age of Ultron Ant - Man Phase Three Captain America : Civil War Doctor Strange Guardians of the Galaxy Vol. 2 Spider - Man :
Homecoming Thor : Ragnarok Black Panther Avengers : Infinity War production Ant - Man and the Wasp Untitled Avengers film production Television series ABC
Agents of S.H.I.E.L.D. episodes season 1 5 characters Agent Carter season 1 characters Inhumans `` Behold ... The Inhumans '' `` Those Who Would Destroy Us ''
Netflix Daredevil season 1 characters Jessica Jones season 1 characters Luke Cage season 1 characters Iron Fist season 1 characters The Defenders The Punisher
Hulu Runaways Freeform Cloak & Dagger Unaired pilot Most Wanted Other Short films Item 47 Agent Carter All Hail the King Digital series WHIH Newsfront Agents of
S.H.I.E.L.D.
</item 2>

<item 3>
Most Wanted (TV pilot)
^ Jump up to : Bucksbaum , Sydney ( March 18 , 2016 ) . `` How Will ' Agents of SHIELD ' Set Up Spinoff ' Marvel 's Most Wanted ' ? '' . The Hollywood Reporter
. Archived from the original on August 20 , 2016 . Retrieved August 20 , 2016 . Jump up ^ Carinacas , Peter ( February 17 , 2016 ) . `` Artisans Booked on '
Marvel 's Most Wanted , ' ' Pearl , ' ' Dirty Dancing ' and ' Stronger ' '' . Variety . Archived from the original on July 14 , 2017 . Retrieved July 14 , 2017
. Jump up ^ Carinacas , Peter ( March 15 , 2016 ) . `` Agencies Book Artisans on ' Thor : Ragnarok , ' ' Sugar Queen , ' ' Chagrin Falls ' and ' Bunker Hill '
'' . Variety . Archived from the original on March 20 , 2016 . Retrieved March 20 , 2016 .
</item 3>

<item 4>
Most Wanted (TV pilot)
: Slingshot Tie - in comics Fury 's Big Week Cast and characters Film cast Television series cast Phil Coulson Erik Selvig Trevor Slattery Claire Temple Music
Iron Man The Incredible Hulk Iron Man 2 Thor Captain America : The First Avenger The Avengers Iron Man 3 Thor : The Dark World Captain America : The Winter
Soldier Guardians of the Galaxy Avengers : Age of Ultron Ant - Man Captain America : Civil War Luke Cage Doctor Strange Guardians of the Galaxy Vol. 2 Spider -
Man : Homecoming Thor : Ragnarok MCU - inspired media Video games Iron Man The Incredible Hulk Iron Man 2 Thor : God of Thunder Captain America : Super Soldier
Iron Man 3 Lego Marvel 's Avengers Attraction Guardians of the Galaxy -- Mission : Breakout ! Book Portal Live - action television programs based on Marvel
Comics TV series Current Agents of S.H.I.E.L.D.
</item 4>

<item 5>
Most Wanted (TV pilot)
At that time , the producers were prepping `` if - come '' orders , `` deals with writers that will come into effect in the event a pilot is picked ( up ) to
series '' . On May 12 , 2016 , the pilot was passed on by ABC , with Lee 's successor Channing Dungey explaining that Most Wanted `` did not feel as strong as
some of the other pilots that we shot . We talked about it with Marvel and we all came to an agreement that we want to figure out what the next show is that we
do together , is something that we all feel is as creatively strong as it can be . '' However , Dungey said that ABC was open to the series being shopped to
another network if Marvel found `` another home '' for it . Loeb also acknowledged this possibility , but said that the series was designed `` to do a very
specific thing '' alongside S.H.I.E.L.D. on ABC . References ( edit ) ^ Jump up to : `` 2016 ABC Pilots '' . Deadline.com . February 22 , 2016 . Archived from
the original on February 23 , 2016 .
</item 5>

<item 6>
Most Wanted (TV pilot)
( is ) in ? '' Palicki said the pilot is less based in Marvel mythology and more focused on the two characters , whose dynamic she compared to Mr. and Mrs.
Smith . Blood added , `` It 's exploring how you make a relationship work with the backdrop of all this crazy stuff that goes on '' in their world . Bell and
Zbyszewski worked together on Morse and Hunter 's storyline for the third season of Agents of S.H.I.E.L.D. , preparing them to move over to the spin - off ,
with Bell explaining that it would set up Most Wanted by defining exactly who the characters are , such as Hunter and his lack of loyalty to S.H.I.E.L.D. and to
ideologies -- `` nothing specific about the show , it 's just who Hunter is . '' Blood noted that Hunter is `` willing to ignore the rules and regulations to
get the right thing done . Sometimes , Bobbi needs that kick up the backside to send her in that direction . By the same token , Hunter needs Bobbi 's rationale
sometimes to make sure he does n't get in trouble again . ''
</item 6>

<item 7>
Most Wanted (TV pilot)
Archived from the original on February 23 , 2016 . Retrieved February 22 , 2016 . ^ Jump up to : `` Oded Fehr and Fernanda Andrade Join ' Marvel 's Most Wanted
' '' . Marvel.com . March 25 , 2016 . Archived from the original on March 26 , 2016 . Retrieved March 25 , 2016 . ^ Jump up to : Khatchatourian , Maane (
February 14 , 2015 ) . `` ' Agents of SHIELD ' Promotes Adrianne Palicki to Series Regular '' . Variety . Archived from the original on February 15 , 2015 .
Retrieved February 15 , 2015 . ^ Jump up to : Abrams , Natalie ( March 23 , 2016 ) . `` Agents of S.H.I.E.L.D. 's Adrianne Palicki , Nick Blood on that
emotional exit '' . Entertainment Weekly . Archived from the original on March 25 , 2016 . Retrieved March 25 , 2016 .
</item 7>

<item 8>
Most Wanted (TV pilot)
( since 2013 ) Daredevil ( since 2015 ) Jessica Jones ( since 2015 ) Luke Cage ( since 2016 ) Legion ( since 2017 ) Iron Fist ( since 2017 ) Inhumans ( since
2017 ) The Gifted ( since 2017 ) Former Spidey Super Stories ( 1974 -- 77 ) The Amazing Spider - Man ( 1977 -- 79 ) The Incredible Hulk ( 1978 -- 82 ) Spider -
Man ( Toei ) ( 1978 -- 79 ) Night Man ( 1997 -- 99 ) Mutant X ( 2001 -- 04 ) Blade : The Series ( 2006 ) Agent Carter ( 2015 -- 16 ) Powers ( 2015 -- 16 ) The
Defenders ( 2017 ) Upcoming The Punisher ( 2017 ) Runaways ( 2017 ) Cloak & Dagger ( 2018 ) Unaired pilot Most Wanted TV films Spider - Man The Incredible Hulk
The Return of the Incredible Hulk Dr.
</item 8>

<item 9>
Most Wanted (TV pilot)
^ Jump up to : Schwartz , Terri ( March 22 , 2016 ) . `` Agents of SHIELD EP Jeff Bell on Mockingbird and Hunter Departure and Marvel 's Most Wanted '' . IGN .
Archived from the original on March 23 , 2016 . Retrieved March 23 , 2016 . Jump up ^ Schwartz , Terri ( January 9 , 2016 ) . `` Agents of SHIELD Showrunners
Explain Marvel 's Most Wanted Spinoff Plan '' . IGN . Archived from the original on January 10 , 2016 . Retrieved January 10 , 2016 . ^ Jump up to : Lovett ,
Jamie ( October 27 , 2015 ) . `` EXCLUSIVE Agents Of S.H.I.E.L.D. EP Talks Secret Warriors , Civil War , Last Week 's Shocking Death & More '' . ComicBook.com .
Archived from the original on October 27 , 2015 . Retrieved October 28 , 2015 . ^ Jump up to : Bucksbaum , Sydney ( March 18 , 2016 ) .
</item 9>

<item 10>
Most Wanted (TV pilot)
Retrieved May 13 , 2015 . ^ Jump up to : Goldberg , Lesley ( August 20 , 2015 ) . `` Adrianne Palicki , Nick Blood to Star in Marvel Pilot for ABC '' . The
Hollywood Reporter . Archived from the original on August 21 , 2015 . Retrieved August 21 , 2015 . ^ Jump up to : Wagmeister , Elizabeth ( August 20 , 2015 ) .
`` Marvel 's Mockingbird Series Starring Adrianne Palicki Lands ABC Pilot Order ( EXCLUSIVE ) '' . Variety . Archived from the original on August 21 , 2015 .
Retrieved August 21 , 2015 . ^ Jump up to : Schwartz , Terri ( January 9 , 2016 ) . `` Marvel 's Most Wanted Going to Pilot at ABC '' . IGN . Archived from the
original on January 10 , 2016 . Retrieved January 10 , 2016 . ^ Jump up to : Schwartz , Terri ( March 22 , 2016 ) .
</item 10>

<item 11>
Most Wanted (TV pilot)
Strange Captain America Captain America II : Death Too Soon The Incredible Hulk Returns The Trial of the Incredible Hulk The Death of the Incredible Hulk Power
Pack Generation X Nick Fury : Agent of S.H.I.E.L.D. Man - Thing See also Marvel Television List of Marvel Cinematic Universe television series Marvel Cinematic
Universe portal Television in the United States portal Superhero fiction portal 2010s portal Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Most_Wanted_(TV_pilot)&oldid=800040909 '' Categories : American action television series American drama television
series American science fiction television series English - language television programs Espionage television series Marvel Cinematic Universe television
programs Serial drama television series Television pilots not picked up as a series Television series by ABC Studios Television spin - offs Unaired television
pilots Hidden categories : Good articles Talk Contents About Wikipedia Suomi 中文 Edit links This page was last edited on 11 September 2017 , at 07 : 06 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy .
</item 11>

<item 12>
Most Wanted (TV pilot)
Retrieved March 25 , 2016 . ^ Jump up to : Abrams , Natalie ( July 25 , 2014 ) . `` Agents of S.H.I.E.L.D. Reveals New Characters , Carter Adds Captain
Directors '' . TV Guide . Archived from the original on July 26 , 2014 . Retrieved July 25 , 2014 . ^ Jump up to : Andreeva , Nellie ( January 26 , 2016 ) . ``
' Marvel 's Most Wanted ' ABC Pilot Casts Delroy Lindo As Dominic Fortune '' . Deadline.com . Archived from the original on January 26 , 2016 . Retrieved
January 27 , 2016 . Jump up ^ Huver , Scott ( April 22 , 2016 ) . `` '' Marvel 's Most Wanted '' Co-Star Andrade Promises An `` Unpredictable '' Series `` .
Comic Book Resources . Archived from the original on April 22 , 2016 . Retrieved April 22 , 2016 . ^ Jump up to : `` Marvel 's Most Wanted '' .
</item 12>

<item 13>
Most Wanted (TV pilot)
The series would have been based on storylines occurring at the end of that second season , but ABC passed on the project . In August 2015 , the series was
reinvented as Most Wanted and received a pilot order from ABC . The cast was filled out in early 2016 , and production was completed by late March . The episode
was co-produced by ABC Studios and Marvel Television . In May 2016 , ABC announced that it would not pick up the pilot to series , and would look to develop
other series with Marvel instead . Contents ( hide ) 1 Premise 2 Cast and characters 2.1 Main 2.2 Guests 3 Production 3.1 Development 3.2 Writing 3.3 Casting
3.4 Filming 3.5 Marvel Cinematic Universe tie - ins 4 No pick - up and future 5 References 6 External links Premise ( edit ) Ex-spies and ex-spouses Bobbi Morse
and Lance Hunter are on the run trying to uncover a conspiracy against them . With no help from S.H.I.E.L.D.
</item 13>

<item 14>
Most Wanted (TV pilot)
It is set in the Marvel Cinematic Universe ( MCU ) , sharing continuity with the films and other television series of the franchise , and is a spin - off from
Marvel 's Agents of S.H.I.E.L.D. The pilot was created and written by Jeffrey Bell and Paul Zbyszewski , and directed by Billy Gierhart . The pilot revolves
around the characters of Bobbi Morse and Lance Hunter , ex-S.H.I.E.L.D. agents and ex-spouses on the run , with Adrianne Palicki and Nick Blood reprising their
respective roles of Morse and Hunter from Agents of S.H.I.E.L.D. . Delroy Lindo , Fernanda Andrade , and Oded Fehr also starred in the pilot . A television
series featuring Morse entered development for ABC Family in July 2011 , but never materialized . The character subsequently appeared in the second season of
Agents of S.H.I.E.L.D. along with Hunter , and plans for a spin - off centered on the duo , with Palicki and Blood attached , began in April 2015 .
</item 14>

<item 15>
Most Wanted (TV pilot)
By April 2015 , Marvel was developing a spin - off series focused on those characters with Agents of S.H.I.E.L.D. showrunner Jeffrey Bell and writer Paul
Zbyszewski . The spin - off would be based on storylines occurring at the end of the second season of Agents of S.H.I.E.L.D. , and would receive its own pilot
rather than a backdoor pilot . Palicki and Blood were in final discussions to headline the potential new series , but ABC passed on the project by May 7 , 2015
, when they announced their series renewals , cancellations , and pickups . ABC entertainment president Paul Lee explained , `` We thought the right thing now
is to leave ( Palicki and Blood ) on S.H.I.E.L.D. , because S.H.I.E.L.D. is so strong on ( sic ) the moment , '' though he did not rule out returning to the
spin - off in the future . Blood and Palicki returned as principal cast members for the third season of Agents of S.H.I.E.L.D.
</item 15>

<item 16>
Most Wanted (TV pilot)
That March , Oded Fehr and Fernanda Andrade were also cast in the pilot , as a `` well - known character '' from the comics and Fortune 's niece Christina
Santos , respectively . Additionally , guest stars for the pilot include Mckenna Grace as Zoe Abel , Laura Allen as Olivia , and Damon Dayoub . Filming ( edit )
Filming on the pilot took place in early 2016 , with Billy Gierhart directing . Production began following that of the Agents of S.H.I.E.L.D. episode `` Parting
Shot '' , and was completed by late March . William O. Hunter , who worked on Marvel 's The Avengers , served as production designer , with Christine Bieselin
Clark as costume designer . Marvel Cinematic universe tie - ins ( edit ) On potential crossovers with Agents of S.H.I.E.L.D.
</item 16>

<item 17>
Most Wanted (TV pilot)
Retrieved March 20 , 2016 . Jump up ^ Andreeva , Nellie ( April 29 , 2016 ) . `` PILOTS 2016 : Pre-Screenings Buzz Edition '' . Deadline.com . Archived from the
original on August 20 , 2016 . Retrieved August 20 , 2016 . Jump up ^ Goldberg , Leslie ( May 2 , 2016 ) . `` 10 TV Pilots Likely to Score Series Pickups '' .
The Hollywood Reporter . Archived from the original on August 20 , 2016 . Retrieved August 20 , 2016 . Jump up ^ Andreeva , Nellie ( May 10 , 2016 ) . `` ' Time
After Time ' Among Pilots Making Tentative Writers Deals As Field Narrows '' . Deadline.com . Archived from the original on August 20 , 2016 . Retrieved August
20 , 2016 . Jump up ^ Wagmeister , Elizabeth ( May 12 , 2016 ) . `` ' Marvel 's Most Wanted ' Not Going Forward at ABC '' .
</item 17>

<item 18>
Most Wanted (TV pilot)
`` ' Marvel 's Most Wanted ' Not Going Forward at ABC '' . Variety . Archived from the original on May 13 , 2016 . Retrieved May 13 , 2016 . Jump up ^ Topel ,
Fred ( August 4 , 2016 ) . `` Why ABC Passed on ' Marvel 's Most Wanted ' and ' Agent Carter ' Season 3 ( TCA 2016 ) '' . / Film . Archived from the original on
August 5 , 2016 . Retrieved August 6 , 2016 . Jump up ^ Topel , Fred ( August 8 , 2016 ) . `` Marvel TV 's Jeph Loeb on Fox 's `` Reimagined '' ' Hellfire Club
' Series , ' Cloak and Dagger ' , and More ( TCA 2016 ) `` . / Film . Archived from the original on August 9 , 2016 . Retrieved August 9 , 2016 .
</item 18>

<item 19>
Most Wanted (TV pilot)
^ Jump up to : `` Marvel 's Most Wanted '' . MckennaGrace.com . May 3 , 2016 . Archived from the original on July 14 , 2017 . Retrieved July 14 , 2017 . ^ Jump
up to : Frederick , Brittany . `` Who directed Spider - Man : Homecoming ? '' . Fansided . Archived from the original on July 14 , 2017 . Retrieved July 14 ,
2017 . ^ Jump up to : Walsh , S.M. ( June 6 , 2016 ) . `` ' Stitchers ' Season 3 : Meet the Cast '' . Heavy.com . Archived from the original on July 14 , 2017 .
Retrieved July 14 , 2017 . Jump up ^ Daniels , Hunter ( July 23 , 2011 ) . `` Comic - Con : Marvel TV Announces Development Slate ; Includes Live - Action AKA
Jessica Jones ( Alias ) , The Hulk , Cloak And Dagger , Mockingbird , Animated Hulk And The Agents Of S.M.A.S.H. , More '' .
</item 19>

<item 20>
Most Wanted (TV pilot)
In August 2015 , the spin - off series received new life , reworked as Marvel 's Most Wanted and given a pilot order . Bell and Zbyszewski were again developing
the series , writing the pilot and executive producing . The pair were set to serve as showrunners for the series , if it was picked up . Loeb and Jim Chory
were also attached as executive producers . The series would still focus on Morse and Hunter , with Palicki and Blood both attached , and was described as `` a
new take focusing on the same duo and their continuing adventures . '' In January 2016 , Lee stated that the pilot was `` absolutely '' moving forward ,
praising the script and saying production would begin `` in the next few months . '' In the Agents of S.H.I.E.L.D. episode `` Parting Shot '' , the two
characters were written off that series , having them leave and disavow S.H.I.E.L.D.
</item 20>
=== END ITEM id=cbe3f2c6e70de400 ===

=== ITEM id=f48b6039b4c409cb ===
Gold sentences and facts:
Sentence 0: Marc Predka (born April 21, 1975) better known by his stage name Tha Trademarc, is an American hip hop artist.
  Fact 0.0: Marc Predka was born April 21, 1975.
  Fact 0.1: Marc Predka is better known by his stage name Tha Trademarc.
  Fact 0.2: Marc Predka is an American hip hop artist.
Sentence 1:  He first came to prominence when he and his first cousin, WWE wrestler John Cena, collaborated on the 2005 album "You Can't See Me", including Cena's entrance theme "The Time Is Now".
  Fact 1.0: Marc Predka first came to prominence when he collaborated with his first cousin, John Cena.
  Fact 1.1: John Cena is a WWE wrestler.
  Fact 1.2: Marc Predka and John Cena collaborated on the 2005 album 'You Can't See Me'.
  Fact 1.3: The album 'You Can't See Me' includes Cena's entrance theme 'The Time Is Now'.
Sentence 2: "The Time Is Now" is a song by professional wrestler, actor, and hip hop musician John Cena.
  Fact 2.0: 'The Time Is Now' is a song by John Cena.
  Fact 2.1: John Cena is a professional wrestler.
  Fact 2.2: John Cena is an actor.
  Fact 2.3: John Cena is a hip hop musician.

Retrieved items:
<item 1>
Den Za Nas
Den Za Nas (in Macedonian: Ден за нас ) is the title of the fourth Macedonian language album by the Macedonian superstar Toše Proeski released in 2004.

 It is a 2-CD set which contains all of the songs performed on the National final in order to select a song for the Eurovision Song Contest 2004 with which
Proeski would represent Macedonia in the contest.

 The winning song was "Life" which qualified for the final and finished on the 14th place in the final.

 Some extra songs such as "Dzvezdo Severnice", "Me Sakaš So Zborovi", "Ima Li Den Za Nas" and others were recorded especially for the album.
</item 1>

<item 2>
Anthem for the Underdog
Anthem for the Underdog is the third album by the rock band 12 Stones.

 It was released on August 14, 2007.

 The first single "Lie to Me", was made available on 12 Stones' MySpace and official website along with the second single "Anthem For The Underdog", which was
used in the movie "Never Back Down".

 Both singles charted in the top 30 on the Mainstream Rock Tracks chart, while "It Was You" charted in the top 10 on Christian Rock charts.

 The third single, "Adrenaline", was the theme song for the Met-Rx World's Strongest Man competition in 2007.

 "Anthem for the Underdog" debuted at No. 53 on the "Billboard" 200, and stayed on the chart for four weeks.
</item 2>

<item 3>
Treat (album)
Treat is a split cassette shared between by Dutch punk band The Ex and Scottish ex-pat tour mates Dog Faced Hermans.

 The album was recorded live while the two bands toured Europe together and was released only on cassette in 1990.

 That year the two bands also collaborated on the single "Lied der Steinklopfer" ("Stonestamper's Song") released under the name Ex Faced Hermans, as well as
sharing live sound engineer Gert-Jan, credited as a full member of the Dog Faced Hermans who continued to tour with The Ex for more than a decade.
</item 3>

<item 4>
Danja (record producer)
Floyd Nathaniel "Nate" Hills (born February 22, 1982), professionally known as Danja , is an American record producer and songwriter from Virginia Beach,
Virginia.

 He has produced songs for prominent artists such as Justin Bieber, Monica, Britney Spears, Usher, Keri Hilson, T.I., Nelly Furtado, Kevin Cossom, Ciara, Mariah
Carey, Timbaland, Madonna, J. Cole, Kanye West, Whitney Houston, Missy Elliott, M.I.A., Justin Timberlake, JoJo, Joe Jonas, Simple Plan, The Clutch, Pink,
T-Pain, Diddy, Meek Mill, Björk and Duran Duran.
</item 4>

<item 5>
The Preytells
The Preytells were an Australian indie rock band from Perth, formed in 2004 by Jessica Bennett (a.k.a. Audrey Tell) on lead guitar and backing vocals, Simon
Okely (a.k.a. Will Tell) on guitar and lead vocals, Jaclyn Pearson on drums and percussion and Cameron Stewart on bass guitar and backing vocals.

 Their sole album, "Flood Songs/June Songs", was issued in September 2009; before they disbanded later that year.

 Their single, "Shout!"

 ( May 2008), was nominated for WAM Song of the Year in the Pop category in 2008; while, "Lord Hold My Hand", was nominated for the same category in 2009.
</item 5>

<item 6>
Mike Mattison
Mike Mattison is an American musician and vocalist of the Grammy Award-winning blues rock/soul group, the Tedeschi Trucks Band, as well as lead vocalist and
co-founder of the blues rock trio Scrapomatic.

 Mattison's vocal sound has been described as "strong," with an "expressive blues voice".

 As lead vocalist of Scrapomatic, he picked up a nomination for Minnesota Music Awards best male vocalist, and both he and co-founder Paul Olsen were also
nominated for best R&B Group.

 Mattison was previously the lead vocalist of the Grammy Award winning Derek Trucks Band and has been a main songwriter of all three bands.

 He is also an active essayist who publishes on music and poetry.

 Since 2013 Mattison and Ernest Suarez have edited “Hot Rocks: Songs and Verse,” an ongoing feature in Five Points: A Journal of Literature and Art.
</item 6>

<item 7>
Motion City Soundtrack discography
The following is the discography of Motion City Soundtrack, an American rock band that formed in Minneapolis, Minnesota in 1997.

 The band's line-up consisted of vocalist and guitarist Justin Pierre, lead guitarist Joshua Cain, keyboardist Jesse Johnson, bassist Matthew Taylor, and
drummer Tony Thaxton.

 Over the course of their nearly twenty-year career, the group toured heavily and released six studio albums, the majority on independent label Epitaph Records.

 The band's sound, at times described as pop punk or emo, made notable use of the Moog synthesizer.
</item 7>

<item 8>
Rebuild (song)
"Rebuild" is a song written by Jon Foreman of Switchfoot and Matt Thiessen of Relient K.

 The song was written in conjunction with the bands' 2007 Appetite for Construction Tour, featuring members from all three bands on tour, Switchfoot, Relient K,
and Ruth.

 Thiessen sang second vocals, and Dustin Ruth of Ruth played harmonica.
</item 8>

<item 9>
Paul Epworth
Paul Richard Epworth (born 25 July 1974 in Bishop's Stortford, Hertfordshire) is an English music producer, musician, and songwriter.

 His production and writing credits include Adele, Rihanna, and Maxïmo Park amongst many others.

 On 12 February 2012 at the 54th Grammy Awards, Epworth won four Grammy Awards for Producer of the Year, Album of the Year (Adele's "21"), and Song of the Year
and Record of the Year (for "Rolling in the Deep").

 He won the Academy Award for Best Original Song alongside Adele, for "Skyfall".

 His sister Mary Epworth is a singer and songwriter.

 He is a member of the Music Producers Guild.

 He also has a record label, Wolf Tone, whose artists include Glass Animals, Rosie Lowe and Plaitum.

 He has won 'Producer of the Year' at the BRIT Awards three times, the most recent in 2015.

 At the 59th Grammy Awards in 2017, Epworth won a Grammy for Album of the Year for his work on Adele's 25".
</item 9>

<item 10>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 10>

<item 11>
Matt Thiessen
Matthew Arnold "Matt" Thiessen (born August 12, 1980) is a Canadian-American musician, singer and songwriter known for being co-founder, lead singer, guitarist,
pianist, and primary songwriter for the Christian rock band Relient K.

 With Relient K, he has released eight full-length albums, including three that were certified Gold, and three that peaked in the top twenty on the "Billboard"
200.

 Outside of his work with Relient K, Thiessen maintains a low-profile side project called Matthew Thiessen and the Earthquakes.

 In 2009, he co-produced and collaborated on Owl City's album "Ocean Eyes".
</item 11>

<item 12>
Phil Driscoll
Phil Driscoll (born November 9, 1947) is a trumpeter, singer, composer, and producer.

 He performs in varying music genres and styles which include rock and roll, rhythm and blues, and patriotic music, and is best known for his work in Christian
music and his longterm Christian ministry.

 In 1985, Driscoll won the Grammy Award for Best Gospel Performance – Duo/Group for a duet with Debby Boone on "Keep the Flame Burning", and he has been
nominated for three additional Grammys, two for Best Gospel Performance – Male and one for Best Gospel/Pop Album.

 He has also won three Dove Awards for his music, and the 1999 Christian Country Music Association Award for Best Musician.

 In 2006, Driscoll was found guilty on 2 counts of tax evasion and one count of conspiracy, and was sentenced to serve one year in Federal prison, beginning on
March 14, 2007.
</item 12>

<item 13>
Zach Crowell
Zach Crowell is a Grammy Award-winning songwriter and record producer, who was born and raised in Nashville, Tennessee.

 Crowell is involved in a joint publishing deal with Warner/Chappell Music, Combustion Music and Taperoom Music.
</item 13>

<item 14>
Praises to the War Machine
Praises to the War Machine is the debut and only solo release/album by heavy metal vocalist Warrel Dane from Nevermore, released on April 25, 2008.

 The album was produced by Peter Wichers, who was tapped by Dane to work on the album while Wichers was still a member of Soilwork.

 After leaving that band in 2007, Wichers co-wrote the album with Dane and played on eight of its tracks.

 Soilwork drummer Dirk Verbeuren and former Himsa guitarist Matt Wicklund also played on the album.

 Nevermore guitarist Jeff Loomis and the band's touring guitarist at the time Chris Broderick make guest appearances, along with James Murphy, who had performed
on the Nevermore album "This Godless Endeavor".

 "Praises to the War Machine" includes two cover songs, The Sisters of Mercy's "Lucretia My Reflection" and "Patterns" by Paul Simon.

 Dane had previously covered a Simon song on Nevermore's album "Dead Heart in a Dead World".
</item 14>

<item 15>
Greg Davis (musician)
Greg Davis is an American electronic musician who has recorded albums drawing from a wide variety of sources, including guitar, field recording, various
world/ethnic/traditional instruments, percussion, and voice, all processed through digital manipulation.

 After years of experience in hip-hop groups, jazz combos, free improvisation, and experimental composition, Davis moved toward computer-based music in 1997.

 At Depaul University in Chicago, he studied classical and jazz guitar alongside composition and jazz studies.

 In 1997, he started his own label, Autumn Records, to release his own music and the music of others.

 Davis moved to Boston in 1999 to pursue a master's degree in composition (which he received in June 2001) while independently immersing himself in the study of
electronic music.

 Since 2001, he has played shows all around the world and released records on a number of different labels.

 He has collaborated with Keith Fullerton Whitman, Ben Vida, Sebastien Roux, Chris Weisman, Steven Hess, Jeph Jerman, Akron/Family, Toby Aronson (as
Harmonizer), and Zach Wallace (as Sun Circle).
</item 15>

<item 16>
Soul to Preach To
"Soul to Preach To" is the first single released from Fuel's album "Puppet Strings".

 It is also the first single released featuring original lead singer Brett Scallions since Fuel's 2003 studio album "Natural Selection".
</item 16>

<item 17>
Tha Trademarc
Marc Predka (born April 21, 1975) better known by his stage name Tha Trademarc, is an American hip hop artist.

 He first came to prominence when he and his first cousin, WWE wrestler John Cena, collaborated on the 2005 album "You Can't See Me", including Cena's entrance
theme "The Time Is Now".

 He also appeared in the music videos of the songs, "Bad Bad Man" and "Right Now" with Cena.

 Prior to the album, Trademarc appeared on Cena's first WWE DVD "Word Life".

 He now works as a classroom specialist for the Peace Corps of America.
</item 17>

<item 18>
Peter Wichers
Peter Wichers is best known as one of the founding members of Swedish melodic death metal band, Soilwork.

 From 1995 until late 2005, when he announced his departure from the band, he was known as the lead guitarist and also a songwriter, especially on their
"Stabbing the Drama" album., He rejoined Soilwork in 2008 and played on 2010s The Panic Broadcast and in June 2012 he quit Soilwork for the second time.

 After leaving Soilwork, he filled in for Adam Dutkiewicz when he was injured on Killswitch Engage's European tour.

 More recently, he has collaborated with singers from across the melodic death metal genre including Anders Fridén, former band mate Björn "Speed" Strid and
John Bush (vocalist of Anthrax) to make a CD much in the same style as "Roadrunner United", entitled "Nuclear Blast All-Stars".

 He also co-wrote Warrel Dane's solo record "Praises to the War Machine".
</item 18>

<item 19>
Brand New Love Affair (song)
"Brand New Love Affair," sometimes alternatively listed as "Brand New Love Affair (Parts I and II)", is a song written by James Pankow for the group Chicago and
recorded for their album Chicago VIII.

 The song peaked at #61 on the charts.

 Guitarist Terry Kath sings the first half while bassist Peter Cetera sings the second half.

 Keyboardist Robert Lamm played the distinctive Fender Rhodes electric piano on the song—the intro particularly showcases its lush vibrato bell-like sound.
</item 19>

<item 20>
The Time Is Now (John Cena song)
"The Time Is Now" is a song by professional wrestler, actor, and hip hop musician John Cena.

 It is the current entrance theme Cena uses as he makes his entrance to the ring.

 Currently wrestling for WWE, Cena recorded the song in 2005 for his debut studio album, "You Can't See Me".
</item 20>
=== END ITEM id=f48b6039b4c409cb ===

=== ITEM id=116294817ec41a8d ===
Gold sentences and facts:
Sentence 0: This Academy Awards ceremony is notable for Peter Finch becoming the first posthumous winner of an Oscar for acting , a feat matched only by fellow Australian Heath Ledger 32 years later ; Finch had suffered a fatal heart attack in mid-January . Beatrice Straight set another record by becoming the actor with the shortest performance ever in a film to win an acting Oscar , with only five minutes and two seconds of screen - time in Network . Network , along with All the President 's Men , were the two biggest champs of the ceremony with four Oscars each , but Best Picture and Best Director ultimately went to Rocky .
  Fact 0.0: This Academy Awards ceremony is notable for Peter Finch becoming the first posthumous winner of an Oscar for acting.
  Fact 0.1: Peter Finch's posthumous acting Oscar was matched only by fellow Australian Heath Ledger, 32 years later.
  Fact 0.2: Peter Finch had suffered a fatal heart attack in mid-January.
  Fact 0.3: Beatrice Straight set a record as the actor with the shortest performance ever in a film to win an acting Oscar.
  Fact 0.4: Beatrice Straight's performance in Network had only five minutes and two seconds of screen time.
  Fact 0.5: Beatrice Straight won an acting Oscar for her performance in Network.
  Fact 0.6: Network and All the President's Men were the two biggest winners of the ceremony.
  Fact 0.7: Network won four Oscars.
  Fact 0.8: All the President's Men won four Oscars.
  Fact 0.9: Best Picture and Best Director ultimately went to Rocky.

Retrieved items:
<item 1>
49th Academy Awards
USA -- Barbara Kopple Hollywood on Trial -- David Helpern Off the Edge -- Michael Firth People of the Wind -- Anthony Howarth and David Koff Volcano : An
Inquiry into the Life and Death of Malcolm Lowry -- Donald Brittain and John Kramer Number Our Days -- Lynne Littman and Barbara Myerhoff American Shoeshine
Blackwood The End of the Road Universe Best Live Action Short Film Best Animated Short Film In the Region of Ice -- Peter Werner Kudzu -- Marjorie Anne Short
The Morning Spider -- Julian Chagrin and Claude Chagrin Nightlife -- Claire Wilbur and Robin Lehman Number One -- Dyan Cannon and Vince Cannon Leisure --
Suzanne Baker Dedalo -- Manfredo Manfredi The Street -- Caroline Leaf and Guy Glover Best Original Score Best Original Song Score or Adaptation Score The Omen
-- Jerry Goldsmith Obsession -- Bernard Herrmann ( posthumous nomination ) The Outlaw Josey Wales -- Jerry Fielding Taxi Driver -- Bernard Herrmann ( posthumous
nomination ) Voyage of the Damned -- Lalo Schifrin Bound for Glory -- Leonard Rosenman Bugsy Malone -- Paul Williams A Star Is Born -- Roger Kellaway Best
Original Song Best Sound ``
</item 1>

<item 2>
The Deer Hunter
Michael Deeley , Michael Cimino , John Peverall Nominated BAFTA Award for Best Direction Michael Cimino Nominated BAFTA Award for Best Actor in a Leading Role
Robert De Niro Nominated BAFTA Award for Best Actress in a Leading Role Meryl Streep Nominated BAFTA Award for Best Original Screenplay Deric Washburn , Michael
Cimino , Louis Garfinkle , Quinn K. Redeker Nominated BAFTA Award for Best Actor in a Supporting Role Christopher Walken Nominated BAFTA Award for Best Editing
Peter Zinner Won BAFTA Award for Best Cinematography Vilmos Zsigmond Won BAFTA Award for Best Sound Richard Portman , William McCaughey , Aaron Rochin , Darin
Knight Nominated Directors Guild of America Awards 1978 Directors Guild of America Award for Outstanding Directing -- Feature Film Michael Cimino Won 36th
Golden Globe Awards Golden Globe Award for Best Motion Picture -- Drama Barry Spikings Nominated Golden Globe Award for Best Director Michael Cimino Won Golden
Globe Award for Best Actor -- Motion Picture Drama Robert De Niro Nominated Golden Globe Award for Best Screenplay Deric Washburn Nominated Golden Globe Award
for Best Supporting Actor -- Motion Picture Christopher Walken
</item 2>

<item 3>
49th Academy Awards
Tony Tony Vivante Performer `` Ave Satani '' from The Omen Streisand , Barbra Barbra Streisand Performer `` Evergreen ( Love Theme from A Star Is Born ) '' from
A Star Is Born Ann - Margret , Ann - Margret Performer `` Magic Circle ( Reprise ) '' ( hide ) Academy Awards Academy of Motion Picture Arts and Sciences (
AMPAS ) Records Most wins per ceremony Oscar season Governors Awards Nicholl Fellowships in Screenwriting Pre-show Awards of Merit Best Picture Director Actor
Actress Supporting Actor Supporting Actress Adapted Screenplay Original Screenplay Animated Feature Documentary Feature Foreign Language Film Animated Short
Film Documentary Short Subject Live Action Short Film Cinematography Costume Design Film Editing Makeup and Hairstyling Original Score Original Song Production
Design Sound Editing Sound Mixing Visual Effects Special awards Governors Awards Academy Honorary Award Irving G. Thalberg Memorial Award Jean Hersholt
Humanitarian Award Special Achievement Academy Award Academy Scientific and Technical Awards Academy Award of Merit ( non-competitive ) Scientific and
Engineering Award Technical Achievement Award John A. Bonner Medal of Commendation Gordon E.
</item 3>

<item 4>
49th Academy Awards
Lillian Lillian Hellman Presenter of the Documentary Awards Diamond , Neil Neil Diamond Presenter of the award for Best Original Song Mailer , Norman Norman
Mailer Presenter of the Writing Awards Moreau , Jeanne Jeanne Moreau Presenter of the award for Best Director Dobson , Tamara Tamara Dobson Presenter of the
award for Best Costume Design Ullmann , Liv Liv Ullmann Presenter of the award for Best Actor Fletcher , Louise Louise Fletcher Presenter of the award for Best
Actress Nicholson , Jack Jack Nicholson Presenter of the award for Best Picture Performers ( edit ) Name Role Performed Conti , Bill Bill Conti Musical arranger
and conductor Orchestral Ann - Margret , Ann - Margret Performer `` Magic Circle ( It All Started in Someone 's Head ) `` Albert , Edward Edward Albert
Performer `` A World That Never Was '' from Half a House Vereen , Ben Ben Vereen Performer `` Gonna Fly Now '' from Rocky Jones , Tom Tom Jones Performer ``
Come to Me '' from The Pink Panther Strikes Again Vivante , Tony Tony Vivante Performer `` Ave Satani '' from The Omen Streisand ,
</item 4>

<item 5>
The Deer Hunter
In addition , the film was nominated in four other categories : Best Actor in a Leading Role -- Robert De Niro ( lost to Jon Voight for Coming Home ) Best
Actress in a Supporting Role -- Meryl Streep ( lost to Maggie Smith for California Suite ) Best Cinematography -- Vilmos Zsigmond ( lost to Néstor Almendros for
Days of Heaven ) Best Writing , Screenplay Written Directly for the Screen -- Michael Cimino , Deric Washburn , Louis Garfinkle and Quinn Redeker ( lost to
Robert C. Jones , Waldo Salt and Nancy Dowd for Coming Home ) Golden globes ( edit ) Cimino won the film 's only Golden Globe Award for Best Director . Other
nominations the film included Best Motion Picture -- Drama , De Niro for Best Motion Picture Actor -- Drama , Walken for Best Motion Picture Actor in a
Supporting Role , Streep for Best Motion Picture Actress in a Supporting Role , and Washburn for Best Screenplay -- Motion Picture . Complete list of awards (
edit ) Award Recipients and nominees Result 51st Academy Awards Academy Award for Best Picture Barry Spikings , Michael Deeley ,
</item 5>

<item 6>
49th Academy Awards
producers John G. Avildsen -- Rocky Alan J. Pakula -- All the President 's Men Ingmar Bergman -- Face to Face Sidney Lumet -- Network Lina Wertmüller -- Seven
Beauties Best Actor Best Actress Peter Finch -- Network as Howard Beale Robert De Niro -- Taxi Driver as Travis Bickle Giancarlo Giannini -- Seven Beauties as
Pasqualino William Holden -- Network as Max Schumacher Sylvester Stallone -- Rocky as Rocky Balboa Faye Dunaway -- Network as Diana Christensen Marie -
Christine Barrault -- Cousin Cousine as Marthe Talia Shire -- Rocky as Adriana Pennino Sissy Spacek -- Carrie as Carrie White Liv Ullmann -- Face to Face as
Jenny Isaksson Best Supporting Actor Best Supporting Actress Jason Robards -- All the President 's Men as Ben Bradlee Ned Beatty -- Network as Arthur Jensen
Burgess Meredith -- Rocky as `` Mickey '' Goldmill Laurence Olivier -- Marathon Man as Dr.
</item 6>

<item 7>
Summer of '42
On this point , Raucher said in May 2002 that his ten percent of the gross , in addition to royalties from book sales , `` has paid bills ever since . '' As
well as being a commercial success , Summer of ' 42 also received rave critical reviews . It went on to be nominated for over a dozen awards , including Golden
Globe Awards for `` Best Motion Picture -- Drama '' and `` Best Director '' , and five Academy Award nominations for Best Original Music Score , Best
Cinematography , Best Editing , Best Writing - Story and Best Screenplay . Ultimately , the film won two awards : the 1972 44th Academy Awards Oscar for
Original Dramatic Score , and the 1971 BAFTA Anthony Asquith Award for Film Music , both to Michel Legrand . It counted among its fans Stanley Kubrick , who had
the film play on a television in a scene in The Shining .
</item 7>

<item 8>
Gerald Ford
Buckley Ronald Reagan Harold Stassen Third party and independent candidates American Party Nominee Thomas J. Anderson American Independent Party Nominee Lester
Maddox Communist Party Nominee Gus Hall VP nominee Jarvis Tyner Libertarian Party Nominee Roger MacBride VP nominee David Bergland People 's Party Nominee
Margaret Wright VP nominee Benjamin Spock Prohibition Party Nominee Ben Bubar VP nominee Earl Dodge Socialist Workers Party Nominee Peter Camejo VP nominee
Willie Mae Reid U.S. Labor Party Nominee Lyndon LaRouche Other 1976 elections : House Senate Gubernatorial Theodore Roosevelt Award winners 1967 : Eisenhower
1968 : Saltonstall 1969 : White 1970 : Hovde 1971 : Kraft Jr . 1972 : Holland 1973 : Bradley 1974 : Owens 1975 : Ford 1976 : Hamilton 1977 : Bradley 1978 :
Zornow 1979 : Chandler 1980 : Cooley 1981 : Linkletter 1982 : Cosby 1983 : Palmer 1984 : Lawrence 1985 : Fleming 1986 : Bush 1987 : Zable 1988 : Not presented
1989 : Ebert 1990 :
</item 8>

<item 9>
49th Academy Awards
Kline Logan 's Run -- Ernest Laszlo Network -- Owen Roizman A Star Is Born -- Robert L. Surtees Best Film Editing Rocky -- Richard Halsey and Scott Conrad All
the President 's Men -- Robert L. Wolfe Bound for Glory -- Robert C. Jones and Pembroke J. Herring Network -- Alan Heim Two - Minute Warning -- Eve Newman and
Walter Hannemann Special Achievement Award ( edit ) Carlo Rambaldi , Glen Robinson , and Frank Van der Veer for the visual effects of King Kong L.B.
</item 9>

<item 10>
The Deer Hunter
51st Academy Awards ( edit ) The Deer Hunter won five Oscars at the 51st Academy Awards in 1979 : Best Picture -- Barry Spikings , Michael Deeley , Michael
Cimino and John Peverall ( John Wayne 's final public appearance was to present the award ) Best Director -- Michael Cimino Best Actor in a Supporting Role --
Christopher Walken Best Film Editing -- Peter Zinner Best Sound -- Richard Portman , William McCaughey , Aaron Rochin and Darin Knight .
</item 10>

<item 11>
49th Academy Awards
Beatrice Straight set another record by becoming the actor with the shortest performance ever in a film to win an acting Oscar , with only five minutes and two
seconds of screen - time in Network . Network , along with All the President 's Men , were the two biggest champs of the ceremony with four Oscars each , but
Best Picture and Best Director ultimately went to Rocky . Piper Laurie was nominated for Best Supporting Actress for Carrie ( 1976 ) , her first role since her
Best Actress - nominated performance in The Hustler ( 1961 ) , thus being nominated for two consecutive roles , fifteen years apart . Network became the second
film ( after A Streetcar Named Desire ) to win three acting Oscars , and the last , as of the 90th Academy Awards , to receive five acting nominations . It was
also the eleventh of fifteen films ( to date ) to receive nominations in all four acting categories . This year 's Academy Awards is also notable for the first
ever female nominee for Best Director , Lina Wertmüller for Seven Beauties .
</item 11>

<item 12>
The Deer Hunter
Deric Washburn Nominated Golden Globe Award for Best Supporting Actor -- Motion Picture Christopher Walken Nominated Golden Globe Award for Best Supporting
Actress -- Motion Picture Meryl Streep Nominated Los Angeles Film Critics Association Awards 1978 Los Angeles Film Critics Association Award for Best Director
Michael Cimino Won National Society of Film Critics Awards 1978 National Society of Film Critics Award for Best Film 2nd place National Society of Film Critics
Award for Best Supporting Actor Christopher Walken 3rd place National Society of Film Critics Award for Best Supporting Actress Meryl Streep Won 1978 New York
Film Critics Circle Awards New York Film Critics Circle Award for Best Film Won New York Film Critics Circle Award for Best Actor Robert De Niro 3rd place New
York Film Critics Circle Award for Best Supporting Actor Christopher Walken Won New York Film Critics Circle Award for Best Supporting Actress Meryl Streep 3rd
place Writers Guild of America Award Writers Guild of America Award for Best Original Screenplay Deric Washburn , Michael Cimino , Louis Garfinkle , Quinn K.
Redeker Nominated Legacy ( edit ) The Deer Hunter was one of the first , and most controversial ,
</item 12>

<item 13>
49th Academy Awards
Christian Szell Burt Young -- Rocky as Paulie Pennino Beatrice Straight -- Network as Louise Schumacher Jane Alexander -- All the President 's Men as Judy
Graham Hoback Jodie Foster -- Taxi Driver as Iris Steensma Lee Grant -- Voyage of the Damned as Lillian Rosen Piper Laurie -- Carrie as Margaret White Best
Screenplay Written Directly for the Screen Best Screenplay Based on Material from Another Medium Network -- Paddy Chayefsky Cousin Cousine -- Jean - Charles
Tacchella and Danièle Thompson The Front -- Walter Bernstein Rocky -- Sylvester Stallone Seven Beauties -- Lina Wertmüller All the President 's Men -- William
Goldman based on the book by Carl Bernstein and Bob Woodward Bound for Glory -- Robert Getchell based on the book by Woody Guthrie Fellini 's Casanova --
Federico Fellini and Bernardino Zapponi based on the autobiography Histoire de ma vie by Giacomo Casanova The Seven - Per - Cent Solution -- Nicholas Meyer
based on his novel Voyage of the Damned -- David Butler and Steve Shagan based on the book by Gordon Thomas and Max Morgan Witts Best Documentary Feature Best
Documentary Short Subject Harlan County , USA -- Barbara
</item 13>

<item 14>
49th Academy Awards
and Frank Van der Veer for the visual effects of King Kong L.B. Abbott , Glen Robinson , and Matthew Yuricich for the visual effects of Logan 's Run Irving G.
Thalberg Memorial Award ( edit ) Pandro S. Berman Multiple nominations and Awards ( edit ) These films had multiple nominations : 10 nominations : Network and
Rocky 8 nominations : All The President 's Men 6 nominations : Bound for Glory 4 nominations : Seven Beauties , A Star is Born and Taxi Driver 3 nominations :
Cousin Cousine and Voyage of the Damned 2 nominations : Carrie , Face to Face , Fellini 's Casanova , The Incredible Sarah , King Kong , Logan 's Run , The Omen
and The Seven - Per - Cent Solution The following films received multiple awards . 4 wins : All the President 's Men and Network 3 wins : Rocky 2 wins : Bound
for Glory Presenters and performers ( edit ) The following individuals , listed in order of appearance , presented awards or performed musical numbers .
Presenters ( edit ) Name Role Simms , Hank Hank Simms Announcer of the 49th annual Academy Awards Mirisch ,
</item 14>

<item 15>
49th Academy Awards
49th Academy Awards - wikipedia 49th Academy Awards Jump to : navigation , search 49th Academy Awards Date March 28 , 1977 Site Dorothy Chandler Pavilion Los
Angeles , California , U.S. Hosted by Richard Pryor Ellen Burstyn Jane Fonda Warren Beatty Produced by William Friedkin Directed by Marty Pasetta Highlights
Best Picture Rocky Most awards All the President 's Men and Network ( 4 ) Most nominations Network and Rocky ( 10 ) TV in the United States Network ABC Duration
3 hours , 38 minutes ← 48th Academy Awards 50th → The 49th Academy Awards were presented Monday , March 28 , 1977 , at the Dorothy Chandler Pavilion in Los
Angeles , California . The ceremonies were presided over by Richard Pryor , Ellen Burstyn , Jane Fonda , and Warren Beatty . This Academy Awards ceremony is
notable for Peter Finch becoming the first posthumous winner of an Oscar for acting , a feat matched only by fellow Australian Heath Ledger 32 years later ;
Finch had suffered a fatal heart attack in mid-January .
</item 15>

<item 16>
49th Academy Awards
Hank Hank Simms Announcer of the 49th annual Academy Awards Mirisch , Walter Walter Mirisch ( AMPAS President ) Gave opening remarks welcoming guests to the
awards ceremony Chase , Chevy Chevy Chase Explains the voting rules to the public O'Neal , Tatum Tatum O'Neal Presenter of the award for Best Supporting Actor
Feldman , Marty Marty Feldman Presenter of the Short Films Awards Scheider , Roy Roy Scheider Presenter of the Special Achievement Award Keller , Marthe Marthe
Keller Presenter of the award for Best Art Direction Ali , Muhammad Muhammad Ali Sylvester Stallone Presenters of the award for Best Supporting Actress Holden ,
William William Holden Presenter of the award for Best Film Editing Skelton , Red Red Skelton Presenter of the award for Best Sound Tyson , Cicely Cicely Tyson
Presenter of the Irving G. Thalberg Memorial Award to Pandro S. Berman Sutherland , Donald Donald Sutherland Presenter of the award for Best Cinematography
Bailey , Pearl Pearl Bailey Presenter of the award for Best Foreign Language Film Ann - Margret Presenter of the Music Awards Hellman , Lillian Lillian Hellman
Presenter of the Documentary Awards Diamond ,
</item 16>

<item 17>
49th Academy Awards
Mitchell , Richard Tyler and Douglas Williams A Star Is Born -- Robert Glass , Robert Knudson , Tom Overton and Dan Wallin Best Foreign Language Film Best
Costume Design Black and White in Color ( Côte d'Ivoire ) Cousin Cousine ( France ) Jacob the Liar ( East Germany ) Nights and Days ( Poland ) Seven Beauties (
Italy ) Fellini 's Casanova -- Danilo Donati Bound for Glory -- William Ware Theiss The Incredible Sarah -- Anthony Mendleson The Passover Plot -- Mary Wills
The Seven - Per - Cent Solution -- Alan Barrett Best Art Direction Best Cinematography All the President 's Men -- Art Direction : George Jenkins ; Set
Decoration : George Gaines The Incredible Sarah -- Art Direction : Elliot Scott ; Set Decoration : Norman Reynolds The Last Tycoon -- Art Direction : Gene
Callahan and Jack T. Collis ; Set Decoration : Jerry Wunderlich Logan 's Run -- Art Direction : Dale Hennesy ; Set Decoration : Robert De Vestel The Shootist --
Art Direction : Robert F. Boyle ; Set Decoration : Arthur Jeph Parker Bound for Glory -- Haskell Wexler King Kong -- Richard H.
</item 17>

<item 18>
The Deer Hunter
and most controversial , major theatrical films to be critical of the American involvement in Vietnam following 1975 when the war officially ended . While the
film opened the same year as Hal Ashby 's Coming Home , Sidney Furie 's The Boys in Company C , and Ted Post 's Go Tell the Spartans , it was the first film
about Vietnam to reach a wide audience and critical acclaim , culminating in the winning of the Oscar for Best Picture .
</item 18>

<item 19>
49th Academy Awards
The two events conflicted again five years later in 1982 . Contents ( hide ) 1 Winners and nominees 1.1 Special Achievement Award 1.2 Irving G. Thalberg
Memorial Award 1.3 Multiple nominations and awards 2 Presenters and performers 2.1 Presenters 2.2 Performers 3 See also 4 References Winners and Nominees ( edit
) Peter Finch , Best Actor winner Faye Dunaway , Best Actress winner Jason Robards , Best Supporting Actor winner Beatrice Straight , Best Supporting Actress
winner Winners are listed first , highlighted in boldface and indicated with a double dagger ( ) . Best Picture Best Director Rocky -- Robert Chartoff and Irwin
Winkler , producers All the President 's Men -- Walter Coblenz , producer Bound for Glory -- Robert F. Blumofe and Harold Leventhal , producers Network --
Howard Gottfried , producer Taxi Driver -- Julia Phillips and Michael Phillips , producers John G. Avildsen -- Rocky Alan J.
</item 19>

<item 20>
The Deer Hunter
( 1968 ) Midnight Cowboy ( 1969 ) Patton ( 1970 ) The French Connection ( 1971 ) The Godfather ( 1972 ) The Sting ( 1973 ) The Godfather Part II ( 1974 ) One
Flew Over the Cuckoo 's Nest ( 1975 ) 1976 -- 2000 Rocky ( 1976 ) Annie Hall ( 1977 ) The Deer Hunter ( 1978 ) Kramer vs. Kramer ( 1979 ) Ordinary People ( 1980
) Chariots of Fire ( 1981 ) Gandhi ( 1982 ) Terms of Endearment ( 1983 ) Amadeus ( 1984 ) Out of Africa ( 1985 ) Platoon ( 1986 ) The Last Emperor ( 1987 ) Rain
Man ( 1988 ) Driving Miss Daisy ( 1989 ) Dances with Wolves ( 1990 ) The Silence of the Lambs ( 1991 ) Unforgiven ( 1992 ) Schindler 's List ( 1993 ) Forrest
Gump ( 1994 ) Braveheart ( 1995 ) The English Patient ( 1996 ) Titanic (
</item 20>
=== END ITEM id=116294817ec41a8d ===

=== ITEM id=031fd8a74e4d8435 ===
Gold sentences and facts:
Sentence 0: "For the sedan variant of the car, see Volvo S40."
  Fact 0.0: The sedan variant of the car is described under Volvo S40.
Sentence 1: The Volvo S40 is a compact luxury car marketed and produced by the Swedish manufacturer Volvo Cars from 1995 to 2012 across two generations.
  Fact 1.0: The Volvo S40 is a compact luxury car.
  Fact 1.1: The Volvo S40 is marketed by Volvo Cars.
  Fact 1.2: The Volvo S40 is produced by Volvo Cars.
  Fact 1.3: Volvo Cars is a Swedish manufacturer.
  Fact 1.4: The Volvo S40 was marketed and produced from 1995 to 2012.
  Fact 1.5: The Volvo S40 spanned two generations.

Retrieved items:
<item 1>
Volvo 480
The Volvo 480 is a compact car that was produced in Born, Netherlands, by Volvo from 1986 to 1995.

 It was the first front-wheel drive car made by the automaker.

 The 480 was available in only one body style on a automobile platform related to the Volvo 440/460 five door hatchback and four door sedan models.
</item 1>

<item 2>
Volvo 440/460
The Volvo 440 and 460 are versions of a small family car produced by the Swedish manufacturer Volvo between 1987 and 1996.

 The 440 was introduced in 1987, whilst the 460 followed in 1989.

 They were built at the NedCar factory in Born, The Netherlands.

 The 440 was a five door front wheel drive hatchback and the 460 a saloon.

 They shared many components with the already successful Volvo 480, including floorpan, front and rear suspension, engines, transmission and braking systems.
</item 2>

<item 3>
Volvo P80 platform
The Volvo P80 platform was a Swedish mid-size unibody automobile platform developed and produced by Volvo Cars.

 It was in use from 1991 to 2005.

 It is designed for different wheelbases in front-wheel drive configurations and was adapted to all wheel drive.

 It debuted with the 1991 Volvo 850 and again in autumn 1996 with the Volvo 850 AWD.

 Although heavily modified by TWR, the same basic chassis was used as the underpinnings for the C70.

 After the model year 2000 most P80 models were replaced by their P2 successors, with the exception of the C70 convertible which remained in production until
2005.

 A total of 1,360,522 cars based on this platform were built.
</item 3>

<item 4>
Honda Accord
The Honda Accord is a series of automobiles manufactured by Honda since 1976, best known for its four-door sedan variant, which has been one of the best-selling
cars in the United States since 1989.

 The Accord nameplate has been applied to a variety of vehicles worldwide, including coupes, wagons, hatchbacks and a crossover.

 The Honda Accord mainly competes against cars such as Buick's Regal, Chevrolet's Malibu, Ford's Fusion, Hyundai's Sonata, Kia's Optima, Mitsubishi's Galant,
Nissan's Altima, Toyota's Camry and Volkswagen's Passat.
</item 4>

<item 5>
Ford Five Hundred
The Ford Five Hundred is a full-size sedan that was produced by Ford Motor Company from the 2005 to 2007 model years.

 Deriving its name from the Ford Fairlane 500 and Ford Galaxie 500 popularized during the 1960s, the Five Hundred was introduced alongside the 2006 Ford Fusion
as the replacements of the Ford Taurus.

 The larger of the two vehicles, the Five Hundred would also serve as an unofficial replacement for the Ford Crown Victoria in non-fleet markets.

 The Lincoln-Mercury Division marketed the Ford Five Hundred as the Mercury Montego, slotted below the Mercury Grand Marquis.

 As the Five Hundred was sold solely as a four-door sedan, the role of the Ford Taurus station wagon was taken over by the Ford Freestyle, repackaged as a
crossover SUV.
</item 5>

<item 6>
Volvo FH
The Volvo FH is a heavy truck range produced by Swedish truck manufacturer Volvo Trucks.

 Introduced in late 1993 as FH12 and FH16, production still continues with the now the second generation of FH range model lineup.

 FH stands for Forward control High entry where numbers denominate engine capacity in litres.

 The FH range is one of the most successful truck series ever having sold more than 400,000 units worldwide.
</item 6>

<item 7>
Volvo 300 Series
The Volvo 300 Series is a rear wheel drive small family car sold as both a hatchback and (later) a conventional saloon from 1976 to 1991.

 It was launched in the Netherlands shortly after Volvo acquired a major stake in the passenger car division of DAF in 1973.

 The series consisted of the Volvo 340 (previously 343/345) and the later Volvo 360.
</item 7>

<item 8>
Volvo P2 platform
The Volvo P2 platform is a global full-size unibody automobile platform developed and produced by Volvo.

 It is designed for single wheelbases and is adaptable to front- or all wheel drive configurations.

 It was developed by the automaker before its 1999 acquisition by Ford Motor Company, and debuted with the 1998 Volvo S80.
</item 8>

<item 9>
Volvo Car Gent
Volvo Car Gent (until 2007 known as Volvo Cars Europe Industry N.V.) is an automobile manufacturer located in the port district of Ghent in western Belgium.

 In recent years, the Ghent plant has become the largest Volvo plant in terms of the number of cars produced.

 The company is a wholly owned subsidiary of the Swedish automaker, Volvo Personvagnar AB (Volvo Cars).

 Legally it is part of Volvo Car Belgium NV.

 Its activities comprise welding, painting and final assembly.

 The plant became the only car manufacturing plant in Flanders after Ford Genk closed at the end of 2014.
</item 9>

<item 10>
Volvo S70
The Volvo S70 was a compact executive car produced by Volvo Cars from 1996 to 2000.

 The S70 was essentially a facelifted 850 saloon.

 The S70 was replaced with the Volvo S60.
</item 10>

<item 11>
Volvo Halifax Assembly
The Volvo Halifax Assembly Plant located in Halifax, Nova Scotia was opened on 11 June 1963 by Prince Bertil.

 It was the first assembly plant Volvo opened outside of Sweden and the first non-domestic auto plant in North America.

 Volvo decided to open to the plant to bypass hefty North American import tariffs on foreign goods and to capitalize on the newly signed Canadian/American Auto
Pact.

 The plant was operated by Volvo Canada Limited (now Volvo Cars of Canada Corporation) in Toronto, Ontario and bridged the gap between Volvo of North America
(Rockleigh, New Jersey), Volvo headquarters and the flagship Torslanda plant in Gothenburg.
</item 11>

<item 12>
Volvo SI6 engine
Volvo designed the SI6 ("short inline 6") straight-6 automobile engine for use in 2007 models.

 An evolution of the company's long-used straight-5 Volvo Modular engine, which itself is an evolution of the Volvo B6304 straight six engine, the SI6 can be
mounted transversely for front wheel drive or all wheel drive applications.

 Despite the added cylinder and displacement, the engine remains compact, and is in fact 1 mm shorter than the previous straight-5.

 The engine was initially offered in two displacements — a 3.0 L turbocharged version and a 3.2 L naturally aspirated version.

 Both offered variable cam timing, though only the turbo version varies both the intake and exhaust valves.

 On top of the variable cam timing used on the intake cam of the naturally aspirated engine it also had variable valve lift by using Cam Profile Switching
(CPS).
</item 12>

<item 13>
Volvo B6F
Volvo B609, Volvo B6F and Volvo B6FA were a series of front-engined midibus chassises manufactured by Volvo between 1976 and 1987.

 Its predecessor, the B54 was not a success, while the interim replacement, the BB57 was too large, so in 1976 Volvo launched the B609, which was in many ways
just a Volvo F6 truck chassis without the cab, which meant it had the engine mounted on top of the front axle.

 In 1978 it was replaced by the B6F, which was built in the same way, but a bit more adapted to bus needs.

 Volvo also introduced the B6FA, which was a more conventional front-engined chassis, and a bit larger too.

 While the B6F had max gross weight of 9.3 tonnes the B6FA would manage 12 tonnes.

 While production of the smaller B6F ended in 1982, the B6FA lasted until 1987.
</item 13>

<item 14>
Volvo C30
The Volvo C30 is a near-luxury compact hatchback, manufactured and marketed by Volvo Cars for model years 2006-2013, available across its single generation as a
three-door hatchback.

 Powered by inline-four and straight-five engines, the C30 is variant of the Volvo S40/V50/C70 range, sharing the same Ford C1/Volvo P1 platform.

 Volvo marketed the C30 as a premium hatchback / sports coupe.
</item 14>

<item 15>
Volvo 850
The Volvo 850 is a compact executive car that was produced by the Swedish manufacturer Volvo Cars from 1991 to 1996.

 Designed by Jan Wilsgaard it was available in saloon and estate body styles.

 The 850 was the first front-wheel drive vehicle from Volvo to be sold in North America and also the first all-wheel drive Volvo.

 The range was replaced for 1997 by the Volvo S70 and Volvo V70.
</item 15>

<item 16>
Volvo V50
"For the sedan variant of the car, see Volvo S40."
</item 16>

<item 17>
Volvo S90
The Volvo S90 is an executive sedan manufactured and marketed by Swedish automaker Volvo Cars since 2016.

 Its estate variant is called the Volvo V90.
</item 17>

<item 18>
Volvo 164
The Volvo 164 is a 4-door, 6-cylinder luxury sedan unveiled by Volvo at the Paris Motor Show early in October 1968 and first sold as a 1969 model.

 46,008 164s were built before the car was superseded by the 264 in 1975.

 The 164 was Volvo's first venture into the luxury segment since the end of PV 60 production in 1950, and was the first six-cylinder Volvo since the PV800 last
produced in 1958.
</item 18>

<item 19>
2001–02 Volvo Ocean Race
The 2001–02 Volvo Ocean Race was the eighth edition of the around-the-world sailing event Volvo Ocean Race, and the first under the name Volvo Ocean Race.

 For the 2001–02 the sponsorship of the race was taken over by Volvo and Volvo Cars.

 The race was renamed the Volvo Ocean Race.

 Stopovers were added in Germany, France, and Sweden being the Volvo's three biggest car markets in Europe.

 In addition the points system had been modified significantly in an effort to keep the race competitive until the final leg.

 The previous "points" race having been effectively won two full legs before the final gun.
</item 19>

<item 20>
Volvo S40
The Volvo S40 is a compact luxury car marketed and produced by the Swedish manufacturer Volvo Cars from 1995 to 2012 across two generations.
</item 20>
=== END ITEM id=031fd8a74e4d8435 ===
