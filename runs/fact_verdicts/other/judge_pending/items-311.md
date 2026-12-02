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

=== ITEM id=d3d641feb5afce14 ===
Gold sentences and facts:
Sentence 0: It was confirmed on 25 January 2018 , that Dancing on Ice had been recommissioned for an eleventh series to air in 2019 .
  Fact 0.0: On 25 January 2018, it was confirmed that Dancing on Ice had been recommissioned.
  Fact 0.1: Dancing on Ice was recommissioned for an eleventh series.
  Fact 0.2: The eleventh series is to air in 2019.

Retrieved items:
<item 1>
Dancing on Ice
Shows : Kyran Bracken skated with his new partner ( they have been on Holiday on Ice ) David Seaman and Melanie Lambert showed what to expect on the Tour Clare
Buckfield and Andrei Lipanov did a new performance of `` Reach '' Dancing on Ice : Ice star ( 2009 ) This was shown after the announcement of the bottom two had
been made but before the skate off . It showed Torvill and Dean 's search for an entertainment act on ice , with auditions from all kinds of ice skaters . The
winner skated live on the Dancing on Ice 2009 final and join Torvill and Dean on tour . From a shortlist of 20 acts , Torvill and Dean invited only 4 back to
give another performance in the Dancing on Ice studio . The final 4 were : Hannah and Daniel -- Child pairs skaters Nick Rigby -- Figure skater The Oxford
Freestylers -- Stunt and trick performers The Elody -- Skating girlband The best skater to slip through the net was Grimsby born Daniel Bennett who initially
impressed Christopher Dean on his first audition .
</item 1>

<item 2>
Dancing on Ice
23 27 March 2011 9.35 2011 8.15 7 23 8 January 2012 8.42 25 March 2012 7.01 2012 6.63 8 19 6 January 2013 7.49 10 March 2013 7.36 2013 6.32 9 19 5 January 2014
6.76 9 March 2014 5.98 2014 5.04 10 10 7 January 2018 8.56 11 March 2018 2018 Awards Year Group Award Result Reference ( s ) 2006 National Television Awards
Most Popular Entertainment Programme Nominated 2007 National Television Awards Most Popular Talent Show Nominated 2008 National Television Awards Most Popular
Talent Show Nominated TV Quick Awards Best Talent Show Nominated 2009 National Television Awards Most Popular Talent Show Nominated TV Quick Awards Best Talent
Show Nominated RTS Craft & Design Award Best Costume Design Won RTS Craft & Design Award Best Multicamera Work Nominated RTS Craft & Design Award Best Costume
Design Nominated 2011 National Television Awards Most Popular Talent Show Nominated RTS
</item 2>

<item 3>
Dancing on Ice
itv.com. 4 January 2012 . Archived from the original on 9 January 2012 . Retrieved 4 January 2012 . Jump up ^ `` ' Dancing on Ice ' return date confirmed '' .
Digital Spy. 13 December 2012 . Retrieved 24 December 2012 . Jump up ^ `` Dancing on Ice 2013 celebrity line - up revealed '' . Newsbeat . BBC Online . 18
December 2012 . Retrieved 18 December 2012 . Jump up ^ `` Pamela Anderson , Samia Ghadie and Shayne Ward get their skates on as Dancing on Ice 2013 line - up is
announced '' . Daily Mail . 17 December 2012 . Retrieved 19 December 2012 . Jump up ^ `` ' Dancing on Ice ' returns for All Stars final series '' . Digital Spy.
14 November 2013 . Retrieved 3 December 2013 . Jump up ^ `` Line up revealed tonight ! '' . Jump up ^ `` Dancing on Ice All - Stars cast unveiled '' . 11
December 2013 .
</item 3>

<item 4>
Dancing on Ice
of series 10 No. of episodes 138 Production Executive producer ( s ) Jane Beacon Katie Rawcliffe Location ( s ) Elstree Studios ( 2006 -- 10 , 2012 -- 14 )
Shepperton Studios ( 2011 ) RAF Bovingdon ( 2018 -- ) Running time 60 -- 120 minutes Production company ( s ) ITV Studios Release Original network ITV Picture
format 16 : 9 1080i ( HDTV ) 16 : 9 576i ( SDTV ) Original release Original Series : 14 January 2006 ( 2006 - 01 - 14 ) -- 9 March 2014 ( 2014 - 03 - 09 )
Revived Series : 7 January 2018 ( 2018 - 01 - 07 ) -- present External links Website Dancing on Ice is a British television show presented by Phillip Schofield
alongside Holly Willoughby from 2006 to 2011 , and Christine Bleakley from 2012 to 2014 . The show consists of celebrities and their professional partners
figure skate in front of a panel of judges .
</item 4>

<item 5>
Dancing on Ice
Dancing on Ice - wikipedia Dancing on Ice Jump to : navigation , search This article is about the British series . For elsewhere , see Dancing on Ice around the
world . For the most recent series , see Dancing on Ice ( series 10 ) . Dancing on Ice Title -- card used for the 2018 revival Created by ITV Studios Creative
director ( s ) Christopher Dean ( 2006 -- 2014 ) Jayne Torvill ( 2006 -- 2014 ) Presented by Phillip Schofield Holly Willoughby Christine Bleakley Jordan Banjo
( backstage ) Judges Robin Cousins Karen Barber Jason Gardiner Karen Kresge Nicky Slater Natalia Bestemianova Ruthie Henshall Emma Bunton Louie Spence Katarina
Witt Ashley Roberts Christopher Dean Jayne Torvill Ashley Banjo Voices of Tony Gubba ( 2006 -- 13 ) Simon Reed ( 2013 -- 14 ) Matt Chapman ( 2018 ) Sam
Matterface ( 2018 -- ) Theme music composer Paul Farrer Country of origin United Kingdom Original language ( s ) English No. of series 10 No.
</item 5>

<item 6>
Dancing on Ice
These required elements included : Assisted and unassisted jumps Use of a prop Forming a spiral position Flying above the ice , suspended by a harness A one
footed spin Shadow steps Classic moves of Torvill and Dean , sometimes with a choice between them Cross rolls Toe step sequences Pair spin One unique move Solo
skate Change of edge As of Series 9 , the required skating elements format has been removed . Main series results Series 1 ( 2006 ) Main article : Dancing on
Ice ( series 1 ) The first series began on Saturday 14 January 2006 and ended on Saturday 4 March 2006 , including ten celebrity skaters . The co-presenters
were Phillip Schofield and Holly Willoughby , while The Ice Panel consisted of one - time World Junior Figure Skating champion Nicky Slater , choreographer
Karen Kresge , theatre producer Jason Gardiner , two - time NHK Trophy champion Karen Barber and 1980 Olympic champion Robin Cousins .
</item 6>

<item 7>
Dancing on Ice
Daniel Whiston Robin Cousins Karen Barber Nicky Slater Jason Gardiner Emma Bunton Michael Ball ( week 6 ) Angela Rippon ( week 7 ) 6 9 January 2011 27 March
2011 16 Sam Attwater Brianne Delcourt Robin Cousins Jason Gardiner Emma Bunton N / A 7 8 January 2012 25 March 2012 15 Matthew Wolfenden Nina Ulanova Phillip
Schofield Christine Bleakley Robin Cousins Louie Spence Katarina Witt 8 6 January 2013 10 March 2013 12 10 Beth Tweddle Daniel Whiston Robin Cousins Karen
Barber Jason Gardiner Ashley Roberts 9 5 January 2014 9 March 2014 14 Ray Quinn Maria Filippov Nicky Slater ( weeks 6 & 7 ) 10 7 January 2018 11 March 2018 12
Jake Quickenden Vanessa Bauer Phillip Schofield Holly Willoughby Jordan Banjo ( Backstage ) Christopher Dean Jayne Torvill Jason Gardiner Ashley Banjo N / A
Presenters , judges and coaches Presenters gallery Phillip Schofield ( 2006 -- 2014 ,
</item 7>

<item 8>
Dancing on Ice
the show was renamed following the failure of ITV 's celebrity oriented 2005 summer schedule . Dancing on Ice is frequently compared to the BBC 's Strictly Come
Dancing . In 2004 , the BBC aired a Strictly special entitled Strictly Ice Dancing at Christmas , which was won by England goalkeeper David Seaman ( who was a
contestant in series 1 of Dancing on Ice ) . ITV 's show was given a January premiere amidst network doubts about its viability but became a surprise hit in
Britain , where it became the third highest rated television show of 2006 . It attained an impressive 13 million viewers for the final in March . Britain 's
best - known ice - skating duo and former Olympic champions Jayne Torvill and Christopher Dean help to train the aspiring dancers , and also appear throughout
the show with comments and advice . Head Coach Karen Barber also trains the skaters for the live show . From the beginning , Torvill and Dean opened every
episode with a performance , with the exception of the second , third and fourth shows of the fourth series , when Torvill performed alone due to Dean 's
recovery from a shoulder operation .
</item 8>

<item 9>
Dancing on Ice
The show consists of celebrities and their professional partners figure skate in front of a panel of judges . The series , broadcast on ITV , started on 14
January 2006 and ended on 9 March 2014 after the show 's contract was not renewed by ITV . On 4 September 2017 , it was announced that a revived series would
air on ITV from 7 January 2018 with Schofield and Willoughby returning as hosts alongside a new backstage host , Jordan Banjo . It was confirmed on 25 January
2018 , that Dancing on Ice had been recommissioned for an eleventh series to air in 2019 . Contents ( hide ) 1 Background and history 1.1 Cancellation and
revival 2 Format 3 Series overview 4 Presenters , judges and coaches 5 Professionals 6 Required elements 7 Main series results 7.1 Series 1 ( 2006 ) 7.2 Series
2 ( 2007 ) 7.3 Series 3 ( 2008 ) 7.4 Series 4 ( 2009 ) 7.5 Series 5 ( 2010 ) 7.
</item 9>

<item 10>
Dancing on Ice
The third series began on 13 January 2008 , moving to Sunday nights in the process and ended on 16 March 2008 , when Suzanne Shaw was crowned as the winner .
Schofield and Holly Willoughby returned to co-present , while Nicky Slater , Jason Gardiner and Robin Cousins returned to The Ice Panel . The third series saw
the replacement of judge Natalia Bestemianova by West End star Ruthie Henshall . And for the first time in the history of the series , a contestant withdrew due
to injury , and it was TV presenter Michael Underwood who did so .
</item 10>

<item 11>
Dancing on Ice
5 , 8.5 , 9.0 = 26.0 Eliminated Tessa Sanderson CBE Javelin Gold ( LA 1984 ) Yannick Bonheur 7.5 , 7.5 , 8.0 = 23.0 Eliminated The judges scores were added to
the studio audiences votes to decide the winner . No public vote took place , as the programme was recorded earlier in the year . Dancing on Ice Friday ( 2010 )
A brand new spin - off show for the 2010 series of Dancing on Ice , appropriately called Dancing on Ice Friday , gave viewers the insight to the training of the
celebrities over the last week . It was presented by television presenter Ben Shephard and former contestant and Loose Women star Coleen Nolan . The show was
broadcast from 8 pm to 8.30 pm on Friday evenings on ITV throughout the duration of the main shows season . STV who broadcast the main show did not broadcast
this on the Friday evening but after repeating the previous week 's main show on the following Saturday afternoon . Due to poor ratings , Dancing on Ice Friday
was axed prior to the 2011 series .
</item 11>

<item 12>
Dancing on Ice
The series will be filmed at RAF Bovingdon . Celebrity Known for Professional partner Status Candice Brown The Great British Bake Off winner Matt Evers
Eliminated 1st Stephanie Waring Actress Sylvain Longchambon Eliminated 2nd Perri Shakes - Drayton Athlete Hamish Gaman Eliminated 3rd Cheryl Baker Singer (
Bucks Fizz ) & TV presenter Daniel Whiston Eliminated 4th Lemar Singer , songwriter & producer Melody Le Moal Eliminated 5th Antony Cotton Actor Brandee Malto
Eliminated 6th & 7th Donna Air Actress & TV presenter Mark Hanretty Alex Beresford Weather forecaster Brianne Delcourt Eliminated 8th Kem Cetinay Reality TV
star Alex Murphy Eliminated 9th Max Evans Rugby union player Ale Izquierdo Third place Brooke Vincent Actress Matej Silecky Runner - up Jake Quickenden Singer &
reality TV star Vanessa Bauer Winner Series 11 ( 2019 ) It was announced on 25 January 2018 that Dancing on Ice would return for an eleventh series in 2019 .
The presenters , judges and participating celebrities are yet to be confirmed by ITV .
</item 12>

<item 13>
Dancing on Ice
A highlights DVD for Series 2 was released on 2 April 2007 and a Series 3 highlights DVD was released on 7 April 2008 . There is a Series 4 DVD in The Series 1
-- 5 Boxset ; you can ` t buy it by itself . The Series 5 Highlights DVD was released on 12 April 2010 and the Live Tour 2010 DVD was released on 29 November
2010 . A compilation boxset of highlights of Series 1 -- 5 has also been released . The Live Tours are also filmed at a different location each year by Live
Nation UK Ltd who own the rights to the tours and released on DVD by Universal Media . The Live 25th Bolero Anniversary Tour DVD was released in November 2009 .
References Jump up ^ `` Torvill and Dean skate on to ITV '' . BBC News . 25 November 2004 . Retrieved 23 July 2017 . Jump up ^ Judges -- Karen Barber ITV --
Dancing on Ice Jump up ^ Midgley , Neil ( 28 August 2007 ) . `` Dancing on thin ice '' . The Daily Telegraph .
</item 13>

<item 14>
Dancing on Ice
Unreality TV , 7 February 2010 Jump up ^ Pixie Lott opens Dancing on Ice with Kings of Leon classic STV , 9 February 2010 Jump up ^ `` Dancing on Ice : Make Me
a Star '' . itv.com. 16 January 2008 . Retrieved 18 January 2008 . Jump up ^ `` Dancing On Ice makes Bovingdon its new home '' . www.hemeltoday.co.uk .
Retrieved 7 January 2018 . External links Wikimedia Commons has media related to Dancing on Ice . Dancing on Ice at itv.com Dancing on Ice at stv.
</item 14>

<item 15>
Dancing on Ice
As part of ITV 's new revamped schedule at the start of 2008 , from the third series , the show aired on a Sunday night and featured updated music and new
titles as well as redesigned graphics . The series 3 finale was a massive draw , pulling an average 11.7 million viewers ( up from 9.6 million the previous year
) peaking at 12.6 million viewers over the two - hour slot , up over a million from series 2 . The seventh series began on 8 January 2012 , with Torvill and
Dean as coaches for which they will be paid £ 250,000 each series . Christine Bleakley was announced as the new co-presenter of the show replacing Holly
Willoughby , whilst Katarina Witt and Louie Spence replaced Emma Bunton and Jason Gardiner on the judging panel . On 20 November 2012 , it was announced that
Gardiner was to return to the panel for the 2013 series , replacing Spence .
</item 15>

<item 16>
Dancing on Ice
Dancing on Ice at itv.com Dancing on Ice at stv.tv Dancing on Ice on Facebook Dancing on Ice on Twitter Dancing on Ice on IMDb Dancing on Ice Series 5 6 7 8 9
10 Winners Celebrities Gaynor Faye Kyran Bracken Suzanne Shaw Ray Quinn Hayley Tamaddon Sam Attwater Matthew Wolfenden Beth Tweddle Jake Quickenden
Professionals Daniel Whiston Melanie Lambert Matt Evers Maria Filippov Brianne Delcourt Nina Ulanova Vanessa Bauer Other Professionals Viktoria Borzenkova
Brooke Castile Hamish Gaman Isabelle Gauthier Mark Hanretty Jodeyne Higgins Florentine Houdinière Marika Humphreys Sylvain Longchambon Pamela O'Connor Colin
Ratushniak Sean Rice Łukasz Różycki Todd Sand Olga Sharutenko Michael Zenezini Dancing on Ice around the world Versions United Kingdom United States Poland
Greece Australia Retrieved from `` https://en.wikipedia.org/w/index.
</item 16>

<item 17>
Dancing on Ice
The contestants for the first series were : Celebrity Known for Professional partner Status Tamara Beckwith Socialite Sergey Malyshev Eliminated 1st Andi Peters
TV presenter Tamara Sharp Eliminated 2nd Andrea McLean TV presenter Doug Webster Eliminated 3rd John Barrowman Actor & singer Olga Sharutenko Eliminated 4th
Sean Wilson Actor Marika Humphreys Eliminated 5th Kelly Holmes Olympic middle distance runner Todd Sand Eliminated 6th David Seaman Retired footballer Pam
O'Connor Eliminated 7th Bonnie Langford Actress Matt Evers Third place Stefan Booth Actor & singer Kristina Lenko Runner - up Gaynor Faye Actress Daniel Whiston
Winner Series 2 ( 2007 ) Main article : Dancing on Ice ( series 2 ) The second series began on Saturday 20 January 2007 . In it , 11 celebrities competed ,
compared to ten in the first series . The final was held on Saturday 17 March 2007 . Phillip Schofield and Holly Willoughby returned to co-present , while Nicky
Slater , Jason Gardiner , Karen Barber and Robin Cousins returned to The Ice Panel .
</item 17>

<item 18>
Dancing on Ice
N / A Todd Sand Kelly Holmes N / A Alexandra Schauman N / A Dr. Hilary Jones Dominic Cork Sam Nixon N / A Todd Carty N / A Tamara Sharp Andi Peters N / A Olga
Sharutenko John Barrowman N / A Keith Chegwin N / A Matej Silecky N / A Brooke Vincent Jenna Smith N / A Luke Campbell N / A Katie Stainsby N / A Vanilla Ice N
/ A Gary Lucy N / A Nina Ulanova N / A Steven Arnold Matthew Wolfenden N / A Kyran Bracken N / A Doug Webster Andrea McLean N / A Daniel Whiston Gaynor Faye
Emily Symons Linda Lusardi Roxanne Pallett Hayley Tamaddon Kerry Katona Jennifer Ellison Beth Tweddle Hayley Tamaddon Cheryl Baker Stuart Widdall N / A Coleen
Nolan Tana Ramsay N / A Michael Zenezini N / A Chloe Madeley N / A Lauren Goodger N / A Required elements From Series 1 to 8 , there was an element that the
skaters were required to perform as part of their routines .
</item 18>

<item 19>
Dancing on Ice
Radio Times . 25 January 2018 . Retrieved 27 January 2018 . Jump up ^ `` Dancing on Ice series 3 '' . Digital Spy. 21 May 2007 . Retrieved 21 May 2006 . Jump up
^ `` About the show '' . itv.com. 5 December 2007 . Retrieved 30 December 2007 . Jump up ^ `` Dancing on Ice -- TV3 '' . Tv3.ie . Archived from the original on
15 March 2011 . Retrieved 27 March 2011 . Jump up ^ `` Dancing on Ice dates confirmed News Phillip Schofield '' . Officialphillipschofield.com . Retrieved 24
December 2012 . Jump up ^ `` ' Dancing on Ice ' lineup revealed : Heidi Range , Jennifer Ellison , more -- Dancing on Ice News -- Reality TV '' . Digital Spy. 3
January 2012 . Retrieved 24 December 2012 . Jump up ^ `` Chesney 's ice exit '' . itv.com. 4 January 2012 .
</item 19>

<item 20>
Dancing on Ice
The presenters , judges and participating celebrities are yet to be confirmed by ITV . Series averages All information in this table comes from BARB . including
figures from ITV + 1 and ITV HD channels Series Day # Ep . Premiere Final Aired Average viewers ( in millions ) Date Viewers ( in millions ) Date Viewers ( in
millions ) Saturdays 16 14 January 2006 9.83 4 March 2006 11.68 2006 9.12 18 20 January 2007 9.08 17 March 2007 9.14 2007 8.00 Sundays 20 13 January 2008 9.34
16 March 2008 12.08 2008 8.93 22 11 January 2009 8.83 22 March 2009 11.31 2009 8.86 5 23 10 January 2010 9.64 28 March 2010 9.42 8.28 6 23 9 January 2011 10.23
27 March 2011 9.35 2011 8.
</item 20>
=== END ITEM id=d3d641feb5afce14 ===

=== ITEM id=d000938b463f6962 ===
Gold sentences and facts:
Sentence 0: A subcutaneous injection is administered as a bolus into the subcutis , the layer of skin directly below the dermis and epidermis , collectively referred to as the cutis . Subcutaneous injections are highly effective in administering vaccines and medications such as insulin , morphine , diacetylmorphine and goserelin . Subcutaneous , as opposed to intravenous , injection of recreational drugs is referred to as `` skin popping '' . Subcutaneous administration may be abbreviated as SC , SQ , sub-cu , sub-Q , SubQ , or subcut . Subcut is the preferred abbreviation for patient safety .
  Fact 0.0: A subcutaneous injection is administered as a bolus into the subcutis.
  Fact 0.1: The subcutis is the layer of skin directly below the dermis and epidermis.
  Fact 0.2: The dermis and epidermis are collectively referred to as the cutis.
  Fact 0.3: Subcutaneous injections are highly effective in administering vaccines.
  Fact 0.4: Subcutaneous injections are highly effective in administering medications such as insulin, morphine, diacetylmorphine and goserelin.
  Fact 0.5: Subcutaneous injection of recreational drugs, as opposed to intravenous injection, is referred to as 'skin popping'.
  Fact 0.6: Subcutaneous administration may be abbreviated as SC, SQ, sub-cu, sub-Q, SubQ, or subcut.
  Fact 0.7: Subcut is the preferred abbreviation for patient safety.

Retrieved items:
<item 1>
Glenoid cavity
Glenoid cavity - wikipedia Glenoid cavity Jump to : navigation , search Glenoid cavity Costal surface of left scapula . Glenoid cavity shown in red . Glenoid
cavity shown in red . This cavity articulates with the head of the humerus . Details Identifiers Latin cavitas glenoidalis , fossa glenoidalis Dorlands /
Elsevier c_16 / 12220465 TA A02. 4.01. 019 FMA 23275 Anatomical terms of bone ( edit on Wikidata ) The glenoid cavity or glenoid fossa of scapula is a part of
the shoulder . It is a shallow , pyriform articular surface , which is located on the lateral angle of the scapula . It is directed laterally and forward and
articulates with the head of the humerus ; it is broader below than above and its vertical diameter is the longest . This cavity forms the glenohumeral joint
along with the humerus . This type of joint is classified as a synovial , ball and socket joint .
</item 1>

<item 2>
Subcutaneous injection
otologic , nasal Nasal spray Ear drops Eye drops Ointment Hydrogel Nanosphere suspension Insufflation Mucoadhesive microdisc ( microsphere tablet ) Urogenital
Ointment Pessary ( vaginal suppository ) Vaginal ring Vaginal douche Intrauterine device ( IUD ) Extra-amniotic infusion Intravesical infusion Rectal ( enteral
) Ointment Suppository Enema Solution Hydrogel Murphy drip Nutrient enema Dermal Ointment Topical cream Topical gel Liniment Paste Film DMSO drug solution
Electrophoretic dermal delivery system Hydrogel Liposomes Transfersome vesicles Cream Lotion Lip balm Medicated shampoo Dermal patch Transdermal patch Contact (
rubbed into break in the skin ) Transdermal spray Jet injector Injection , infusion ( into tissue / blood ) Skin Intradermal Subcutaneous Transdermal implant
Organs Intracavernous Intravitreal Intra-articular injection Transscleral Central nervous system Intracerebral Intrathecal Epidural Circulatory ,
</item 2>

<item 3>
Subcutaneous injection
The injection should be given under the skin , into the fat layer . See also ( edit ) Intramuscular injection Intravenous injection Intradermal injection
References ( edit ) Jump up ^ `` subcutaneous injection '' at Dorland 's Medical Dictionary Jump up ^ `` ISMP 's List of Error - Prone Abbreviations , Symbols ,
and Dose Designations '' ( PDF ) . www.ismp.org. 2013 . Retrieved 13 May 2013 . ^ Jump up to : Taylor , C.R. , Lillis , C. , LeMone , P. , Lynn , P. ( 2011 )
Fundamentals of nursing : The art and science of nursing care . Philadelphia : Lippincott Williams & Wilkins , page 749 . Jump up ^ `` Insulin Administration ''
. Diabetes Care . 25 ( suppl 1 ) : s112 -- s115 . January 2002 . doi : 10.2337 / diacare. 25.2007. s112 . ( hide ) Routes of administration ,
</item 3>

<item 4>
Subcutaneous injection
Subcutaneous injection - wikipedia Subcutaneous injection Jump to : navigation , search `` Subcut '' redirects here . For the song by Grand Mixer DXT featuring
Bill Laswell , see Aftermathematics . Play media 3D animation of a subcutaneous injection A subcutaneous injection is administered as a bolus into the subcutis
, the layer of skin directly below the dermis and epidermis , collectively referred to as the cutis . Subcutaneous injections are highly effective in
administering vaccines and medications such as insulin , morphine , diacetylmorphine and goserelin . Subcutaneous , as opposed to intravenous , injection of
recreational drugs is referred to as `` skin popping '' . Subcutaneous administration may be abbreviated as SC , SQ , sub-cu , sub-Q , SubQ , or subcut . Subcut
is the preferred abbreviation for patient safety . Subcutaneous tissue has few blood vessels and so drugs injected here are for slow , sustained rates of
absorption . It is slower than intramuscular injections but still faster than intradermal injections .
</item 4>

<item 5>
Gallbladder
This sits on a thin layer of connective tissue , the lamina propria . The mucosa is curved and collected into tiny outpouchings called rugae . A muscular layer
sits beneath the mucosa . This is formed by smooth muscle , with fibres that lie in longitudinal , oblique and transverse directions , and are not arranged in
separate layers . The muscle fibres here contract to expel bile from the gallbladder . A distinctive feature of the gallbladder is the presence of Rokitansky --
Aschoff sinuses , deep outpouchings of the mucosa that can extend through the muscular layer . The muscular layer is surrounded by a layer of connective and fat
tissue . The outer layer of the fundus of gallbladder , and the surfaces not in contact with the liver , are covered by a thick serosa , which is exposed to the
peritoneum . The serosa contains blood vessels and lymphatics . The surfaces in contact with the liver are covered in connective tissue . Variation ( edit ) The
gallbladder varies in size , shape , and position between different people .
</item 5>

<item 6>
Subcutaneous injection
25.2007. s112 . ( hide ) Routes of administration , dosage forms Oral Digestive tract ( enteral ) Solids Pill Tablet Capsule Pastille Time release technology
Osmotic delivery system ( OROS ) Liquids Decoction Elixir Electuary Emulsion Extended - release syrup Effervescent powder or tablet Herbal tea Hydrogel
Molecular encapsulation Powder Softgel Solution Suspension Syrup Syrup Concentrate for dilution and / or addition of carbonated water Tincture Buccal (
sublabial ) , sublingual Solids Orally disintegrating tablet ( ODT ) Film Lollipop Sublingual drops Lozenges Effervescent buccal tablet Chewing gum Liquids
Mouthwash Toothpaste Ointment Oral spray Respiratory tract Solids Smoking device Dry - powder inhaler ( DPI ) 0 0 Liquids Anaesthetic vaporizer Vaporizer
Nebulizer Metered - dose inhaler ( MDI ) Gas Oxygen mask and Nasal cannula Oxygen concentrator Anaesthetic machine Relative analgesia machine Ophthalmic ,
otologic ,
</item 6>

<item 7>
Serratus anterior muscle
External links ( edit ) Wikimedia Commons has media related to Serratus anterior muscles . Serratus_anterior at the Duke University Health System 's Orthopedics
program Anatomy figure : 04 : 03 - 06 at Human Anatomy Online , SUNY Downstate Medical Center -- `` Superficial muscles of the anterior chest wall . '' Anatomy
figure : 05 : 02 - 07 at Human Anatomy Online , SUNY Downstate Medical Center -- `` Schematic illustration of a transverse section through the axilla . '' ``
Anatomy diagram : 25466.098 - 1 '' . Roche Lexicon -- illustrated navigator . Elsevier . Archived from the original on 2014 - 01 - 01 .
</item 7>

<item 8>
Glenoid cavity
Animation of glenohumeral joint . The muscle shown is supraspinatus muscle . See also ( edit ) Glenopolar angle Notes ( edit ) Jump up ^ The word glenoid is
pronounced / ˈɡliːnɔɪd / or / ˈɡlɛnɔɪd / ( both are common ) and is from Greek : gléne , `` socket '' , reflecting the shoulder joint 's ball - and - socket
form . References ( edit ) Jump up ^ `` Scapulohumeral Rhythm - Physiopedia , universal access to physiotherapy knowledge '' . www.physio-pedia.com . Retrieved
2016 - 09 - 01 . Jump up ^ Larson 2009 , p. 65 Jump up ^ Martin , A.J. ( 2006 ) . Introduction to the Study of Dinosaurs . Second Edition . Oxford , Blackwell
Publishing . pg. 299 - 300 . ISBN 1 - 4051 - 3413 - 5 .
</item 8>

<item 9>
Subcutaneous injection
The 3 / 8 '' and 5 / 8 '' needles are most commonly used . Usually , no more than 1 mL of solution is given , compared to intradermal injections , where no more
than 0.5 mL is usually given . Procedure ( edit ) Subcutaneous injections are inserted at 45 to 90 degree angles , depending on amount of subcutaneous tissue
present and length of needle - a shorter , 3 / 8 '' needle is usually inserted 90 degrees and a 5 / 8 '' needle is usually inserted at 45 degrees . Medication
is administered slowly , about 10 seconds / milliliter . Subcutaneous insulin injections in diabetes mellitus ( edit ) An insulin pump with a subcutaneous
injection site . A person with insulin - dependent ( either type 1 or type 2 ) diabetes mellitus typically injects insulin subcutaneously . The injection should
be given under the skin , into the fat layer .
</item 9>

<item 10>
Glenoid cavity
This type of joint is classified as a synovial , ball and socket joint . The humerus is held in place within the glenoid cavity by means of the long head of the
biceps tendon . This tendon originates on the superior margin of the glenoid cavity and loops over the shoulder , bracing humerus against the cavity . The
rotator cuff also reinforces this joint more specifically with the supraspinatus tendon to hold the head of the humerus in the glenoid cavity . The cavity
surface is covered with cartilage in the fresh state ; and its margins , slightly raised , give attachment to a fibrocartilaginous structure , the glenoid
labrum , which deepens the cavity . This cartilage is very susceptible to tearing . When torn , it is most commonly known as a SLAP lesion which is generally
caused by repetitive shoulder movements . Compared to the acetabulum ( at the hip - joint ) the glenoid cavity is relatively shallow . This makes the shoulder
joint prone to dislocation ( luxation ) . Strong glenohumeral ligaments and muscles prevents dislocation in most cases .
</item 10>

<item 11>
Gallbladder
PMID 7482221 . Jump up ^ Segura - Sampedro , JJ ; Navarro - Sánchez , A ; Ashrafian , H ; Martínez - Isla , A ( February 2015 ) . `` Laparoscopic approach to
the intrahepatic gallbladder . A case report '' . Revista espanola de enfermedades digestivas : organo oficial de la Sociedad Espanola de Patologia Digestiva.
107 ( 2 ) : 122 -- 3 . PMID 25659400 . Archived from the original on March 4 , 2016 . Jump up ^ Dhulkotia , A ; Kumar , S ; Kabra , V ; Shukla , HS ( March 1 ,
2002 ) . `` Aberrant gallbladder situated beneath the left lobe of liver '' . HPB. 4 ( 1 ) : 39 -- 42 . doi : 10.1080 / 136518202753598726 .
</item 11>

<item 12>
Serratus anterior muscle
144 Jump up ^ Giuseppe Milano ; Andrea Grasso ( 16 December 2013 ) . Shoulder Arthroscopy : Principles and Practice . Springer Science & Business Media . pp.
549 -- . ISBN 978 - 1 - 4471 - 5427 - 3 . Jump up ^ Giuseppe Milano ; Andrea Grasso ( 16 December 2013 ) . Shoulder Arthroscopy : Principles and Practice .
Springer Science & Business Media . pp. 551 -- . ISBN 978 - 1 - 4471 - 5427 - 3 . Jump up ^ For Strong Healthy Shoulders , Functional Anatomy Surrounding the
Scapulae by Bill Hartman and Mike Robertson . ^ Jump up to : Brand 2008 , pp. 540 -- 41 Jump up ^ Preuschoft 2004 , pp. 369 -- 72 References ( edit ) Brand ,
R.A. ( 2008 ) . `` Origin and Comparative Anatomy of the Pectoral Limb '' . Clinical Orthopaedics and Related Research . 466 ( 3 ) : 531 -- 42 .
</item 12>

<item 13>
Small intestine
Mitchell ; illustrations by Richard ; Richardson , Paul ( 2005 ) . Gray 's anatomy for students . Philadelphia : Elsevier / Churchill Livingstone . pp. 295 --
299 . ISBN 978 - 0 - 8089 - 2306 - 0 . ^ Jump up to : Schoenwolf , Gary C. ; Bleyl , Steven B. ; Brauer , Philip R. ; Francis - West , Philippa H. ( 2009 ) . ``
Development of the Urogenital system '' . Larsen 's human embryology ( 4th ed . ) . Philadelphia : Churchill Livingstone / Elsevier . p. 237 . ISBN
9780443068119 . Jump up ^ Silk DB ( 1974 ) . `` Progress report . Peptide absorption in man '' . Gut. 15 ( 6 ) : 494 -- 501 . doi : 10.1136 / gut. 15.6. 494 .
PMC 1413009 . PMID 4604970 .
</item 13>

<item 14>
Serratus anterior muscle
, in case of axillary dissection in a surgery for breast cancer ) ) . Damage to this nerve can lead to a winged scapula . Function ( edit ) All three parts
described above pull the scapula forward around the thorax , which is essential for anteversion of the arm . As such , the muscle is an antagonist to the
rhomboids . However , when the inferior and superior parts act together , they keep the scapula pressed against the thorax together with the rhomboids and
therefore these parts also act as synergists to the rhomboids . The inferior part can pull the lower end of the scapula laterally and forward and thus rotates
the scapula to make elevation of the arm possible . Additionally , all three parts can lift the ribs when the shoulder girdle is fixed , and thus assist in
respiration . The serratus anterior is occasionally called the `` big swing muscle '' or `` boxer 's muscle '' because it is largely responsible for the
protraction of the scapula -- that is , the pulling of the scapula forward and around the rib cage that occurs when someone throws a punch .
</item 14>

<item 15>
Subcutaneous injection
musculoskeletal Intravenous Intracardiac Intramuscular Intraosseous Intraperitoneal Nanocell injection Patient - Controlled Analgesia pump PIC line WikiProject
Pharmacy portal Retrieved from `` https://en.wikipedia.org/w/index.php?title=Subcutaneous_injection&oldid=827949994 '' Categories : Dosage forms Routes of
administration Injection ( medicine ) Talk Contents About Wikipedia Dansk Deutsch Español فارسی Français Italiano Nederlands Norsk Polski Português Slovenščina
Türkçe Українська Tiếng Việt 6 more Edit links This page was last edited on 27 February 2018 , at 18 : 16 . Text is available under the Creative Commons
Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a
registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 15>

<item 16>
Glenoid cavity
ISBN 1 - 4051 - 3413 - 5 . This article incorporates text in the public domain from the 20th edition of Gray 's Anatomy ( 1918 ) References ( edit ) Larson ,
Susan G. ( 2009 ) . `` Evolution of the Hominin Shoulder : Early Homo '' . In Grine , Frederick E. ; Fleagle , John G. ; Leakey , Richard E. The First Humans --
Origin and Early Evolution of the Genus Homo . Springer . doi : 10.1007 / 978 - 1 - 4020 - 9980 - 9 . ISBN 978 - 1 - 4020 - 9979 - 3 . ANATOMY & PHYSIOLOGY :
THE UNITY OF FORM AND FUNCTION , SIXTH EDITION Published by McGraw - Hill Written by Kenneth Saladin
http://www.ucsfhealth.org/conditions/glenoid_labrum_tear/index.html External links ( edit ) Wikimedia Commons has media related to Glenoid cavity . Diagram at
cerrocoso.edu Anatomy figure : 03 : 02 - 07 at Human Anatomy Online ,
</item 16>

<item 17>
Serratus anterior muscle
The muscle is inserted along the medial border of the scapula between the superior and inferior angles along with being inserted along the thoracic vertebrae .
The muscle is divided into three named parts depending on their points of insertions : the serratus anterior superior is inserted near the superior angle the
serratus anterior intermediate is inserted along the medial border the serratus anterior inferior is inserted near the inferior angle . Relations ( edit ) The
serratus anterior lies deep to the subscapularis , from which it is separated by the subscapularis ( supraserratus ) bursa . It is separated from the rib by the
scapulothoracic ( infraserratus ) bursa . Nerve supply ( edit ) The serratus anterior is innervated by the long thoracic nerve ( Nerve of Bell ) , a branch of
the brachial plexus . The long thoracic nerve travels inferiorly on the surface of the serratus . The nerve is especially vulnerable during certain types of
surgery ( for example , during lymph node clearance from the axilla ( e.g.
</item 17>

<item 18>
Subcutaneous injection
It is slower than intramuscular injections but still faster than intradermal injections . Contents ( hide ) 1 Injection sites 2 Equipment 3 Procedure 4
Subcutaneous insulin injections in diabetes mellitus 5 See also 6 References Injection sites ( edit ) Subcutaneous injection sites Sites include , The outer
area of the upper arm . The abdomen , from the rib margin to the iliac crest and avoiding a 2 - inch circle around the navel . This has the fastest rate of
absorption among the sites . The front of the thigh , midway to the outer side , 4 inches below the top of the thigh to 4 inches above the knee . This has a
slower rate of absorption than the upper arm . The upper back . The upper area of the buttock , just behind the hip bone . This has the slowest rate of
absorption among the sites . Equipment ( edit ) A 25 to 31 gauge thick , 3 / 8 '' to 1 '' long needle can be used . The size is determined by the amount of
subcutaneous tissue present , which is based on patient build .
</item 18>

<item 19>
Glenoid cavity
edu Anatomy figure : 03 : 02 - 07 at Human Anatomy Online , SUNY Downstate Medical Center Mechanics of Glenohumeral Instability at University of Washington
Department of Orthopaedics ( hide ) Bones of the arm Shoulder girdle , clavicle conoid tubercle trapezoid line costal tuberosity subclavian groove Scapula
fossae ( subscapular , supraspinatous , infraspinatous ) notches ( suprascapular , great scapular ) glenoid cavity tubercles ( infraglenoid , supraglenoid )
spine of scapula acromion coracoid process angles ( superior , inferior , lateral ) Humerus upper extremity : necks ( anatomical , surgical ) tubercles (
greater , lesser ) bicipital groove body : radial sulcus deltoid tuberosity lower extremity : capitulum trochlea epicondyles ( lateral , medial ) supracondylar
ridges ( lateral , medial ) fossae ( radial , coronoid , olecranon ) Forearm Radius near elbow ( head , tuberosity ) near wrist ( ulnar notch , styloid process
,
</item 19>

<item 20>
Glenoid cavity
tuberosity ) near wrist ( ulnar notch , styloid process , Lister 's tubercle ) Ulna near elbow ( tuberosity , olecranon , coronoid process , radial notch ,
trochlear notch ) near wrist ( styloid process ) Hand Carpal bones scaphoid lunate triquetral pisiform trapezium trapezoid capitate hamate hamulus Metacarpal
bones 1st 2nd 3rd 4th 5th Phalanges proximal intermediate distal Retrieved from `` https://en.wikipedia.org/w/index.php?title=Glenoid_cavity&oldid=805938319 ''
Categories : Wikipedia articles incorporating text from the 20th edition of Gray 's Anatomy ( 1918 ) Shoulder Scapula Hidden categories : Articles containing
Greek - language text Medicine infobox template using GraySubject or GrayPage Medicine infobox template using Dorlands parameter Talk Contents About Wikipedia
Deutsch Español فارسی Français Galego Ido Italiano Magyar Português Svenska ไทย Українська Edit links This page was last edited on 18 October 2017 ,
</item 20>
=== END ITEM id=d000938b463f6962 ===

=== ITEM id=00f5aa39ef8613c4 ===
Gold sentences and facts:
Sentence 0: Maximillian Oppenheimer (6 May 1902 – 26 March 1957), known as Max Ophüls (] ), was a German-born film director who worked in Germany (1931–1933), France (1933–1940 and 1950–1957), and the United States (1947–1950).
  Fact 0.0: Maximillian Oppenheimer was born on 6 May 1902.
  Fact 0.1: Maximillian Oppenheimer died on 26 March 1957.
  Fact 0.2: Maximillian Oppenheimer was known as Max Ophüls.
  Fact 0.3: Max Ophüls was a German-born film director.
  Fact 0.4: Max Ophüls worked in Germany from 1931 to 1933.
  Fact 0.5: Max Ophüls worked in France from 1933 to 1940.
  Fact 0.6: Max Ophüls worked in France from 1950 to 1957.
  Fact 0.7: Max Ophüls worked in the United States from 1947 to 1950.
Sentence 1: Shirley Clarke (October 2, 1919 – September 23, 1997) was an American experimental and independent filmmaker.
  Fact 1.0: Shirley Clarke was born on October 2, 1919.
  Fact 1.1: Shirley Clarke died on September 23, 1997.
  Fact 1.2: Shirley Clarke was an American experimental filmmaker.
  Fact 1.3: Shirley Clarke was an American independent filmmaker.

Retrieved items:
<item 1>
Olympia (1938 film)
Olympia is a 1938 German documentary film written, directed and produced by Leni Riefenstahl, documenting the 1936 Summer Olympics, held in the Olympic Stadium
in Berlin, Germany.

 The film was released in two parts: "Olympia 1.

 Teil — Fest der Völker" (Festival of Nations) and "Olympia 2.

 Teil — Fest der Schönheit" (Festival of Beauty).

 It was the first documentary feature film of the Olympic Games ever made.

 Many advanced motion picture techniques, which later became industry standards but which were groundbreaking at the time, were employed —including unusual
camera angles, smash cuts, extreme close-ups, placing tracking shot rails within the bleachers, and the like.

 The techniques employed are almost universally admired, but the film is controversial due to its political context.

 Nevertheless, the film appears on many lists of the greatest films of all time, including "Time" magazine's "All-Time 100 Movies."
</item 1>

<item 2>
Dan Ouellette
Dan Ouellette is an American artist, illustrator, director, author and production designer.

 He began drawing as a child inspired by Escher, Dalí and Moebius.

 His drawings usually begin with very rough sketches and are intended to capture a moment of tension or eroticism.

 His art pushes his audience into areas where people feel less than comfortable, stating that the "US which is so puritanical, our bodies are usually a great
source of anxiety and fear".

 As a production designer, he has designed over fifteen independent feature films in the past decade as well as numerous commercials and music videos.

 He is best known as the director for the music videos "Blue" and "Looking Glass" by The Birthday Massacre, receiving over 4 million combined views on YouTube,
and has directed music videos for the industrial band Android Lust.

 He has done production design for many films over the years including "Chasing Sleep" starring Jeff Daniels.

 Dan's artwork is strongly themed around surrealism and mostly done in pencil.

 As an artist he has exhibited widely.

 He has been published in numerous anthology art books including "Bio-Mannerism" which also features work by H.R.
</item 2>

<item 3>
Jacques Natanson
French writer Jacques Natanson (15 May 1901 – 19 May 1975) first became involved in the movies in 1929 when one of his plays was adapted for the screen.

 He enjoyed a fruitful collaboration with Max Ophüls, on such films as "La Ronde" (1951, earning an Academy Award nomination), "Le Plaisir" (1952) and "Lola
Montès" (1955).
</item 3>

<item 4>
Lois Weber
Lois Weber (June 13, 1879 – November 13, 1939) was an American silent film actress, screenwriter, producer, and director, who is considered "the most important
female director the American film industry has known", and "one of the most important and prolific film directors in the era of silent films".

 Film historian Anthony Slide asserts that: "Along with D.W. Griffith, Weber was the American cinema's first genuine auteur, a filmmaker involved in all aspects
of production and one who utilized the motion picture to put across her own ideas and philosophies."
</item 4>

<item 5>
Oswalt Kolle
Oswalt Kolle (2 October 1928, Kiel – 24 September 2010, Amsterdam) was a German sex educator, who became famous during the late 1960s and early 1970s for his
numerous pioneering books and films on human sexuality.

 His work was translated into all major languages, while his films found an audience of 140 million worldwide.

 In his 1997 book "Open to Both Sides" he came out as bisexual.

 He was awarded the Magnus Hirschfeld Medal in 2000.
</item 5>

<item 6>
The entries span silent-era shorts and dramas through 1979, chiefly American and British comedies, musicals, and romances. They include early trick effects
(*The X-Rays*), Buster Keaton’s *Three Ages*, and films starring George Formby, Gracie Fields, Fred Astaire, Audrey Hepburn, Elvis Presley, Groucho Marx, and
others. Directors include Monty Banks, Elmer Clifton, Ralph Smart, and Alan Crosland. Several films adapt
</item 6>

<item 7>
Sheila Levine Is Dead and Living in New York
Sheila Levine Is Dead and Living in New York is a 1975 film directed by Sidney J. Furie, about a shy young woman who moves to New York City and falls in love
with the boyfriend of her extroverted roommate.

 The film was co-written by Kenny Solms and Gail Parent, and based on her novel.

 The film was shot on location in New York City.
</item 7>

<item 8>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 8>

<item 9>
Maya Deren
Maya Deren (April 29, 1917 – October 13, 1961), born Eleanora Derenkowskaia (Russian: Элеоно́ра Деренко́вская ), was a Russian-American filmmaker and one of the
most important American experimental filmmakers and entrepreneurial promoters of the avant-garde in the 1940s and 1950s.

 Deren was also a choreographer, dancer, film theorist, poet, lecturer, writer and photographer.
</item 9>

<item 10>
Lev Kuleshov
Lev Vladimirovich Kuleshov (Russian: Лев Влади́мирович Кулешо́в ; 13 January [O.S. 1 January] 1899 – 29 March 1970) was a Russian and Soviet filmmaker and film
theorist, one of the founders of the world's first film school, the Moscow Film School.

 He was given the title People's Artist of the RSFSR in 1969.

 He was intimately involved in development of the style of film making known as Soviet montage, especially it's psychological underpinning, including the use of
editing and the cut to emotionally influence the audience, a principle known as the Kuleshov effect.

 He also developed the theory of creative geography, which is the use of the action around a cut to connect otherwise disparate settings into a cohesive
narrative.
</item 10>

<item 11>
Shirley Clarke
Shirley Clarke (October 2, 1919 – September 23, 1997) was an American experimental and independent filmmaker.

 She was also a director and editor to many famous works.
</item 11>

<item 12>
The Sorrow and the Pity
The Sorrow and the Pity (French: Le Chagrin et la Pitié ) is a two-part 1969 documentary film by Marcel Ophüls about the collaboration between the Vichy
government and Nazi Germany during World War II.

 The film uses interviews with a German officer, collaborators, and resistance fighters from Clermont-Ferrand.

 They comment on the nature of and reasons for collaboration.

 The reasons include antisemitism, anglophobia, fear of Bolsheviks and Soviet invasion, the desire for power, and simple caution.
</item 12>

<item 13>
A wide-ranging collection of biographies and film entries covers silent-era pioneers, actors, directors, producers, and cinema-related subjects. Swedish
highlights include Mauritz Stiller, Greta Garbo’s breakthrough in *The Saga of Gösta Berling* (1924), and actors Richard Lund and Paul Seelig; Jacques Feyder’s
*L’Atlantide* (1921) is another landmark. Hollywood figures include Arthur Lubin, Lois Weber, Kevin Brownlow, and Gene Hackman
</item 13>

<item 14>
The entries survey international cinema from silent films to the 1960s, including biographies of composers Giuseppe Verdi and author Émile Zola; several films
about Lucrezia Borgia; and works by Jacques Feyder and Max Ophüls. Ophüls’s films span romantic, historical, and psychological drama, while his son Marcel made
the documentary *The Sorrow and the Pity* about French collaboration during World War II. Other highlights include *The Earrings of
</item 14>

<item 15>
The entries cover international cinema from silent films through the 1960s, including works about Verdi, Zola and Lucrezia Borgia, and films by Jacques Feyder,
Max Ophüls and Mauritz Stiller. Later highlights include John Steiner’s Italian genre films; Ruggero Deodato’s disputed role directing *Hercules, Prisoner of
Evil* and controversial *Cannibal Holocaust*; Stefan Ruzowitzky’s Oscar-winning *The Counterfeit
</item 15>

<item 16>
Elmer Clifton
Elmer Clifton (March 14, 1890 – October 15, 1949) was an American writer, director and actor from the early silent days.

 A collaborator of D.W. Griffith, he appeared in "The Birth of a Nation" (1915) and "Intolerance" (1916) before giving up acting in 1917 to concentrate on work
behind the camera, with Griffith and Joseph Henabery as his mentors.

 His first feature-length solo effort as a director was "The Flame of Youth" with Jack Mulhall.
</item 16>

<item 17>
Max Ophüls
Maximillian Oppenheimer (6 May 1902 – 26 March 1957), known as Max Ophüls (] ), was a German-born film director who worked in Germany (1931–1933), France
(1933–1940 and 1950–1957), and the United States (1947–1950).

 He made nearly 30 films, the latter ones being especially notable: "La Ronde" (1950), "Le Plaisir" (1952), "The Earrings of Madame de..." (1953) and "Lola
Montès" (1955).
</item 17>

<item 18>
Marcel Ophüls
Marcel Ophuls (] ; born 1 November 1927) is a documentary film maker and former actor, best known for his films "The Sorrow and the Pity" and "".
</item 18>

<item 19>
The Earrings of Madame de…
The Earrings of Madame de… (French: Madame de… ] ) is a 1953 drama film directed by Max Ophüls, adapted from Louise Leveque de Vilmorin's period novel by
Ophüls, Marcel Archard and Annette Wadement.

 The film is considered a masterpiece of the 1950s French cinema.

 Andrew Sarris called it "the most perfect film ever made".

 Ophüls said the story's construction attracted him, stating "there is always the same axis around which the action continually turns like a carousel.

 A tiny, scarcely visible axis: a pair of earrings."
</item 19>

<item 20>
Lev Kuleshov (1899–1970), Soviet filmmaker and theorist, pioneered Soviet montage, the Kuleshov effect, and creative geography. Hermann Brunn (1862–1939),
German mathematician, contributed to convex geometry and knot theory. Mercury’s 165-km Chaikovskij crater honors composer Pyotr Tchaikovsky; a 1970 Soviet
biopic about him earned two Oscar nominations. Søren Kierkegaard (
</item 20>
=== END ITEM id=00f5aa39ef8613c4 ===

=== ITEM id=c6c37ee6c16bd8a5 ===
Gold sentences and facts:
Sentence 0: Jürgen Melzer (born 22 May 1981 in Vienna) is an Austrian tennis player.
  Fact 0.0: Jürgen Melzer was born on 22 May 1981.
  Fact 0.1: Jürgen Melzer was born in Vienna.
  Fact 0.2: Jürgen Melzer is an Austrian tennis player.
Sentence 1: Tom Gullikson (born September 8, 1951) is a tennis coach and former professional tennis player from the United States.
  Fact 1.0: Tom Gullikson was born on September 8, 1951.
  Fact 1.1: Tom Gullikson is a tennis coach.
  Fact 1.2: Tom Gullikson is a former professional tennis player.
  Fact 1.3: Tom Gullikson is from the United States.

Retrieved items:
<item 1>
Ernests Gulbis
Ernests Gulbis (] , born 30 August 1988, and nicknamed "The Gull" or "Ernie") is a Latvian professional tennis player.

 In 2008, Gulbis won his first ATP Tour doubles title at the U.S. Men's Clay Court Championships, teaming with Rainer Schüttler, and in 2010 won his first ATP
Tour singles title in the Delray Beach, defeating Ivo Karlović in the final.

 In total, Gulbis has 6 ATP titles to his name and has never lost a final.

 His best performance at a Grand Slam is reaching the semifinals of the 2014 French Open.

 He had previously reached the quarterfinals of the 2008 French Open.

 Gulbis' career-high singles ranking is world No. 10, making him the only Latvian tennis player ever to be ranked inside the top 10 in ATP Singles Ranking.

 He achieved this in June 2014.
</item 1>

<item 2>
2010 Pilot Pen Tennis – Men's Doubles
Julian Knowle and Jürgen Melzer were the defending champions, but Melzer chose not to participate this year.As a result, Knowle partnered with Andy Ram, but
they lost to Robert Lindstedt and Horia Tecău in the semifinals.

 Lindstedt and Tecău went on to win the tournament, after defeating Rohan Bopanna and Aisam-ul-Haq Qureshi in the final 6–4, 7–5.
</item 2>

<item 3>
Jürgen Melzer
Jürgen Melzer (born 22 May 1981 in Vienna) is an Austrian tennis player.

 He reached a career-high singles ranking of world No. 8 in April 2011, and a doubles ranking of world No. 6 in September 2010.

 He is a left-handed tennis player, but is right-handed in everyday life.

 He has a younger brother, Gerald Melzer, with whom he has played doubles in several tournaments.
</item 3>

<item 4>
Gerald Melzer
Gerald Melzer (born 13 July 1990) is a professional Austrian tennis player.

 As a qualifier, he reached the semifinals of Münich in 2015.

 He achieved a career-high singles ranking of world No. 68 in November 2016.
</item 4>

<item 5>
2012 US Open – Men's Doubles
Jürgen Melzer and Philipp Petzschner were the defending champions, but lost in the second round to Jamie Delgado and Ken Skupski.

 Melzer and Petzschner needed a wildcard to compete because they forgot to sign up.

<br>
</item 5>

<item 6>
Kim Warwick
Kim Warwick (born 8 April 1952) is an Australian former professional male tennis player who competed on the ATP Tour from 1970–1987 reaching the final of the
singles Australian Open in 1980.

 He defeated over 35 players ranked in the top 10 including Guillermo Vilas, Raul Ramerez, Vitas Gerulaitis, Jan Kodeš, Bob Lutz and Arthur Ashe.

 Warwick's career-high singles ranking was World No. 15, achieved in 1981.

 He won three singles titles and 26 doubles, including Australian Open 1978 (with Wojtek Fibak) and Australian Open 1980 and 1981, Roland Garros 1986 and also a
runner-up in Australian Open 1985, all of them partnering fellow countryman Mark Edmondson.

 Partnering with Evonne Goolagong, he won the French Open 1972, defeating Françoise Dürr and Jean-Claude Barclay in the final 6–2, 6–4.

 Evonne and Kim were finalists in 1972 at Wimbledon against Rosie Casals and Ilie Năstase who won 6–4, 6–4.
</item 6>

<item 7>
Carly Gullickson
Carly Gullickson (born November 26, 1986) is a former American professional tennis player.
</item 7>

<item 8>
Iveta Benešová
Iveta Benešová (] ) (formerly Melzer, Czech: Melzerová ; born 1 February 1983) is a Czech former professional tennis player.

 She began playing tennis at age of 7 and turned professional in 1998 in Prague.

 She has won two WTA Tour events and one Grand Slam in mixed doubles partnering with Jürgen Melzer at the 2011 Wimbledon Championships.

 On 14 September 2012 she married Jürgen Melzer and adopted his family name.

 She announced her retirement from professional tennis via her Facebook page 13/08/2014.

 In 2015, she divorced Melzer and reverted to using her maiden name.
</item 8>

<item 9>
2006 Generali Ladies Linz – Doubles
Gisela Dulko and Květa Peschke were the defending champions, but competed this year with different partners.

 Dulko teamed up with Michaëlla Krajicek and lost in first round to Eleni Daniilidou and Jasmin Wöhr, while Peschke teamed up with Francesca Schiavone and had
to withdrew in their semifinal match (against Corina Morariu and Katarina Srebotnik) as Schiavone had her right knee injured.
</item 9>

<item 10>
1983 Wimbledon Championships – Men's Doubles
The Men's Doubles tournament at the 1983 Wimbledon Championships was held from August 30 to September 11, 1983, on the outdoor grass courts at the All England
Lawn Tennis and Croquet Club in the Wimbledon district of London, England.

 Peter McNamara and Paul McNamee were the defending champions.

 Peter McNamara did not compete this year while McNamee partnered with Brian Gottfried, losing in the quarterfinals to Anders Jarryd and Hans Simonsson.

 Peter Fleming and John McEnroe won the title, defeating Tim Gullikson and Tom Gullikson in the final.
</item 10>

<item 11>
2005 BNP Paribas Masters – Doubles
Jonas Björkman and Todd Woodbridge were the defending champions, but did not participate together this year.

 Björkman partnered Max Mirnyi, losing in the first round.

 Woodbridge retired from professional tennis earlier in the year.
</item 11>

<item 12>
1983 Bristol Open – Doubles
Tim Gullikson and Tom Gullikson were the defending champions, but Tim Gullikson did not participate this year.

 Tom Gullikson partnered Johan Kriek, losing in the final.
</item 12>

<item 13>
Julian Knowle
Julian Knowle (born 29 April 1974) is an Austrian male professional tennis player.

 Being a born left-hander, Knowle is now one of the few on the ATP Tour who plays his forehand, backhand, and even volleys double-handed.

 He was Austria's most successful doubles player in history by reaching world no. 6 in the ATP doubles rankings in January 2008, before being matched by Jürgen
Melzer, who reached no. 6 in September 2010, and overtaken by Alexander Peya, who reached no. 3 in August 2013.
</item 13>

<item 14>
Pam Teeguarden
Teeguarden was the first woman tennis player signed by Nike.

 She played on the victorious Los Angeles Strings Team Tennis team in 1981 and won the Team Tennis Mixed Doubles Division with Tom Gullikson in 1977; they were
also runners-up in the league that year.
</item 14>

<item 15>
1999 Egger Tennis Festival – Doubles
The 1999 Egger Tennis Festival – Singles was the singles event of the twenty-ninth edition of the Egger Tennis Festival; a WTA Tier IV tournament and the second
most prestigious women's tennis tournament held in Austria.

 Laura Montalvo and Paola Suárez were the defending champions, but they didn't compete together this year.

 Montalvo played with Olga Lugina as the third seed, while Suárez teamed up with Virginia Ruano Pascual as the second seed.
</item 15>

<item 16>
Vitas Gerulaitis
Vytautas Kevin Gerulaitis (July 26, 1954 – September 17, 1994) was an American professional tennis player.

 In 1975, Gerulaitis won the men's doubles title at Wimbledon, partnering with Sandy Mayer.

 He won the men's singles title at one of the two Australian Open tournaments held in 1977 (Gerulaitis won the tournament that was held in December, while
Roscoe Tanner won the earlier January tournament).

 Gerulaitis also won two Italian Open titles, in 1977 and 1979, and the WCT Finals in Dallas, in 1978.
</item 16>

<item 17>
Tom Gullikson
Tom Gullikson (born September 8, 1951) is a tennis coach and former professional tennis player from the United States.
</item 17>

<item 18>
Martin Legner
Martin Legner (born December 17, 1961 in Tyrol) is a professional Austrian wheelchair tennis player who has been ranked number one for wheelchair doubles.

 Legner has won the Australian Open doubles title four times with Robin Ammerlaan since 2000, and has won eight doubles titles.

 Six of them are Australian Open Titles, the other two being French Open titles.

 He has won one French Open and one Australian Open singles title.

 He has represented his country at every Summer Paralympics since 1992, and has competed in both singles and doubles at all of those Games.

 His favorite surfaces are clay and hard court.

 As of April 7, 2007 his highest singles rank was number three.

 Also of that date, he was ranked number six for singles and doubles.

 His wheelchair is manufactured by Kronbickler.

 Legner is a fan of Bob Marley, and listens to his music aside from tennis.
</item 18>

<item 19>
Jorge Lozano
Jorge Lozano (born 17 May 1963 in San Luis Potosí) is a retired professional tennis player from Mexico.

 He reached his highest doubles ranking of World No. 4 in August 1988.

 His highest singles ranking was World No. 51, achieved the following month.

 During his career, he won two mixed doubles titles at the French Open: in 1990 with Arantxa Sánchez, and in 1988 with Lori McNeil.

 He reached the round of 16 in singles at the 1988 US Open and also the semifinal in doubles that same year.

 Qualified twice for the Doubles Masters at the Royal Albert Hall in London and reached the semifinals in 1988.

 In his career, he won nine doubles titles, but no singles titles.

 He turned professional in 1986, and in his career, he won $U.S.739,424 in prize money.

 He was the first player to be beaten by Pete Sampras in the main draw of a Grand Slam tournament, at the French Open in 1989.
</item 19>

<item 20>
2010 US Open – Mixed Doubles
Carly Gullickson and Travis Parrott were the defending champions, but lost in the first round to Gisela Dulko and Pablo Cuevas 2–6, 4–6.
</item 20>
=== END ITEM id=c6c37ee6c16bd8a5 ===
