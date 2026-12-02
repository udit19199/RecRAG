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

=== ITEM id=5a173a7b1d2964ab ===
Gold sentences and facts:
Sentence 0: `` The Glory of Love '' is a song written by Billy Hill , recorded by Benny Goodman in 1936 , whose version was a number one pop hit . In 1951 , R&B vocal group , The Five Keys , had their biggest R&B hit with their version of the song , hitting number one on the R&B chart for four non-consecutive weeks . Although The Five Keys recording sold a reported million copies pressed recordings are very rare .
  Fact 0.0: The Glory of Love is a song.
  Fact 0.1: The Glory of Love was written by Billy Hill.
  Fact 0.2: The Glory of Love was recorded by Benny Goodman in 1936.
  Fact 0.3: Benny Goodman's version of The Glory of Love was a number one pop hit.
  Fact 0.4: In 1951, the R&B vocal group The Five Keys had their biggest R&B hit with their version of The Glory of Love.
  Fact 0.5: The Five Keys' version hit number one on the R&B chart for four non-consecutive weeks.
  Fact 0.6: The Five Keys' recording reportedly sold a million copies.
  Fact 0.7: Pressed recordings of The Five Keys' version are very rare.
Sentence 1: `` The Glory of Love '' Single by Benny Goodman Released 1936 Format 78 rpm vinyl Recorded 1936 Genre Pop Songwriter ( s ) Billy Hill Benny Goodman singles chronology `` The Glory of Love ' '' ( 1936 ) The Glory of Love'1936 The Five Keys singles chronology `` The Glory of Love ' '' ( 1951 ) The Glory of Love'1951 `` Yes Sir , That 's My Baby '' ( 1952 ) Yes Sir , That 's My Baby1952
  Fact 1.0: The Glory of Love is a single by Benny Goodman.
  Fact 1.1: The Glory of Love was released in 1936.
  Fact 1.2: The Glory of Love has the format 78 rpm vinyl.
  Fact 1.3: The Glory of Love was recorded in 1936.
  Fact 1.4: The Glory of Love has the genre pop.
  Fact 1.5: The songwriter of The Glory of Love is Billy Hill.
  Fact 1.6: The Benny Goodman singles chronology lists The Glory of Love (1936).
  Fact 1.7: The Five Keys singles chronology lists The Glory of Love (1951).
  Fact 1.8: The Five Keys singles chronology lists Yes Sir, That's My Baby (1952).

Retrieved items:
<item 1>
Let My Love Open the Door
A cover of the song by Stacey Markus is used at the end of episode nine ( `` The Invitation '' ) of the 2015 Netflix original series Grace and Frankie ,
starring Jane Fonda and Lily Tomlin . The song is featured in a Walmart Christmas holiday television commercial which started airing in early December 2017 .
Lethal Weapon ( TV series ) , season 2 , episode 9 `` Fools Rush In '' play the song performed by `` Rogue wave '' ( 2017 ) . References ( edit ) Jump up ^
Unterberger , Richie ( 2012 - 06 - 14 ) . `` Let My Love Open the Door '' . Rolling Stone . Retrieved 2016 - 10 - 16 . Jump up ^ `` Pete Townshend , ' Empty
Glass ' 100 Best Albums of the Eighties '' . Rolling Stone . 1989 - 11 - 16 . Retrieved 2016 - 10 - 16 . ^ Jump up to : Bac-lac.gc.ca ^ Jump up to : `` Let My
Love Open the Door '' . Songfacts.com .
</item 1>

<item 2>
Let My Love Open the Door
It reached number five in Canada . Contents ( hide ) 1 Background 2 Chart performance 2.1 Weekly charts 2.2 Year - end charts 3 Personnel 4 Covers 5 List of
Films , TV Shows , and Other Media featuring the track 6 References 7 External links Background ( edit ) Although Townshend is a devotee to the religious guru
Meher Baba , he claimed in the liner notes of his Anthology CD that `` Jesus sings '' on the track . `` Let My Love Open the Door '' was released as the second
single from Empty Glass in Britain , where it was backed with the non-album tracks `` Classified '' and `` Greyhound Girl . '' The song was a minor British hit
, reaching # 46 . The song saw more success when it was released as the debut single from Empty Glass in America , where the song reached # 9 . It was Pete
Townshend 's only solo top 10 hit on the Billboard Hot 100 , but The Who 's song `` I Can See For Miles , '' which was written by Townshend , reached the same
position on the chart 13 years earlier .
</item 2>

<item 3>
Let My Love Open the Door
Imdb.com. 2017 - 05 - 12 . Retrieved 2018 - 03 - 30 . External links ( edit ) Lyrics of this song at MetroLyrics ( hide ) Pete Townshend Discography Studio
albums Who Came First Rough Mix ( w / Ronnie Lane ) Empty Glass All the Best Cowboys Have Chinese Eyes White City : A Novel The Iron Man : A Musical
Psychoderelict Classic Quadrophenia Meher Baba tribute albums ( w / Ronnie Lane et al . ) Happy Birthday I Am With Love O ' Parvardigar Live albums Deep End
Live !
</item 3>

<item 4>
Let My Love Open the Door
Billboard Hot 100 59 U.S. Cashbox 92 Personnel ( edit ) Pete Townshend : vocals , guitars , synths John `` Rabbit '' Bundrick : `` straight '' keyboards Simon
Phillips : drums Tony Butler : bass guitar Ted Jensen - mastering engineer Covers ( edit ) A version of this song by Luminate appears on The Covers EP . It was
also covered by M. Ward ( for the 2005 Starbucks compilation album , Sweetheart 2005 : Love Songs ) Christian rock group Audio Adrenaline covered this song on
their 1999 album Underdog . Natalie Imbruglia covered the song on her album Male released in 2015 . Great Big Sea covered the song on their 2012 album XX .
Roger Daltrey covered the song in 2015 for a campaign involving Teen Cancer America and First Citizens Bank . A full version was released in February 2016 ,
with all proceeds going to Teen Cancer America . The group Rogue Wave also covered it in `` Cover me '' released in 2017 .
</item 4>

<item 5>
“God Save the King/Queen” appears in works by Sullivan, Debussy, Paganini, Reger, Weber, Verdi and Britten. Elgar introduced “Land of Hope and Glory” as a song
in 1902 after the planned Coronation Ode premiere was cancelled because of the King’s illness. Ives composed organ variations on “America” at 17 in 1891,
including a polytonal passage later omitted at his father’s request; published in
</item 5>

<item 6>
God Save the Queen
78 ( 1842 ) . Gaetano Donizetti used this anthem in his opera `` Roberto Devereux '' . Joachim Raff used this anthem in his Jubelouverture , Opus 103 ( 1864 )
dedicated to Adolf , Herzog von Nassau , on the 25th anniversary of his reign . Gioachino Rossini used this anthem in the last scene of his `` Il viaggio a
Reims '' , when all the characters , coming from many different European countries , sing a song which recalls their own homeland . Lord Sidney , bass , sings
`` Della real pianta '' on the notes of `` God Save the King '' . Samuel Ramey used to interpolate a spectacular virtuoso cadenza at the end of the song .
Fernando Sor used the anthem in his 12 Studies , Op. 6 : No. 10 in C Major in the section marked ' Maestoso . ' Arthur Sullivan quotes the anthem at the end of
his ballet Victoria and Merrie England .
</item 6>

<item 7>
The Glory of Love (song)
Redding 's cover became a top 20 hit and reached number nineteen on the Billboard R&B Songs chart and number sixty on the Billboard Hot 100 . Charts ( edit )
Weekly charts ( edit ) Chart ( 1967 ) Peak position US Billboard Hot 100 60 US Billboard Hot Rhythm & Blues Songs 19 References ( edit ) Jump up ^ Whitburn ,
Joel ( 2004 ) . Top R&B / Hip - Hop Singles : 1942 - 2004 . Record Research . p. 205 . Jump up ^ Propes , Steve ( 1973 ) . Those Oldies But Goodies : A Guide to
50 's Record Collecting . The Macmillan Company , New York . p. 42 . Jump up ^ Whitburn , Joel ( 2004 ) . Top R&B / Hip - Hop Singles : 1942 - 2004 . Record
Research . p. 486 . Jump up ^ `` allmusic ( ( ( Otis Redding > Awards ) ) ) '' . Billboard . Retrieved 2012 - 11 - 22 .
</item 7>

<item 8>
Joy to the World (Three Dog Night song)
Sugar '' -- The Archies 1970 : `` Bridge over Troubled Water '' -- Simon & Garfunkel 1971 : `` Joy to the World '' -- Three Dog Night 1972 : `` The First Time
Ever I Saw Your Face '' -- Roberta Flack 1973 : `` Tie a Yellow Ribbon Round the Ole Oak Tree '' -- Tony Orlando and Dawn 1974 : `` The Way We Were '' -- Barbra
Streisand 1975 : `` Love Will Keep Us Together '' -- Captain & Tennille 1976 : `` Silly Love Songs '' -- Wings 1977 : `` Tonight 's the Night ( Gonna Be Alright
) '' -- Rod Stewart 1978 : `` Shadow Dancing '' -- Andy Gibb 1979 : `` My Sharona '' -- The Knack Complete list ( 1946 -- 1959 ) ( 1960 -- 1979 ) ( 1980 -- 1999
) ( 2000 -- 2019 ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 8>

<item 9>
God Save the Queen
Some of these are : The French Marquise de Créquy wrote in her Souvenirs that the words `` Grand Dieu , sauvez le Roi ! '' were indeed composed by Jean -
Baptiste Lully in gratitude for the survival by Louis XIV of an anal fistula operation . ( The surgical knife purpose - made for the occasion is on display in
the Musée d'histoire de la médecine . ) Allegedly , Lully had set words by Marie de Brinon to music , and Créquy claimed that the tune was later plagiarised by
Handel , and so adopted by the British as `` un de leurs air nationaux '' . ( The entire story might have been intended as a joke . ) Translated into Latin
under the title Domine , Salvum Fac Regem , it became the French anthem until 1792 . After the Battle of Culloden , the Hanover dynasty supposedly adopted this
melody as the British anthem . James Oswald was a possible author of the Thesaurus Musicus , so may have played a part in the history of the song , but is not a
strong enough candidate to be cited as the composer of the tune .
</item 9>

<item 10>
The Day the Music Died
ISBN 978 - 0 - 89672 - 365 - 8 . Crouse , Richard ( 2012 ) . Who Wrote The Book of Love ? . Random House Digital . ISBN 978 - 0 - 385 - 67442 - 3 . Everitt ,
Rich ( 2004 ) . Falling Stars : Air Crashes That Filled Rock and Roll Heaven . Harbor House . ISBN 978 - 1 - 891799 - 04 - 4 . McDonald , Les ( 2010 ) . The Day
the Music Died . Xlibris Corporation . ISBN 978 - 1 - 4691 - 1356 - 2 . Jennings , Waylon ; Kaye , Lenny ( 1996 ) . Waylon : An Autobiography . Warner Books .
ISBN 978 - 0 - 446 - 51865 - 9 . Schuck , Raymond ( 2012 ) . Do You Believe in Rock and Roll ? Essays on Don Mclean 's American Pie . McFarland .
</item 10>

<item 11>
The excerpts trace several songs and works: golf’s “fore” may come from “fore-caddie,” while Colonel Bogey’s whistle inspired a march; “Wade in the Water” is a
1901-published spiritual with disputed Underground Railroad meanings; and hymns by Spafford and Scriven express faith and comfort. They also note Mozart’s
Symphony No. 40 and Barrett Browning’s love sonnets. Most material concerns “God Save the King/Queen”: its uncertain
</item 11>

<item 12>
Arthur Alexander first released “Where Have You Been (All My Life)” in 1962 as the B-side of “Soldier of Love” on Dot Records. Praised for capturing the
excitement of first love, the song features Alexander’s expressive, mature vocal over an arrangement that grows from bass and drums into a string-rich,
“mini-symphony,” reminiscent of the Drifters’ “There Goes My Baby.”
</item 12>

<item 13>
Let My Love Open the Door
Let My Love Open the Door - wikipedia Let My Love Open the Door Jump to : navigation , search `` Let My Love Open the Door '' Single by Pete Townshend from the
album Empty Glass B - side `` Greyhound Girl '' Released June 4 , 1980 ( US ) Format 7 '' Recorded March 1980 Genre Art rock , new wave Length 2 : 44 Label Atco
Records Songwriter ( s ) Pete Townshend Producer ( s ) Pete Townshend ,
</item 13>

<item 14>
The Glory of Love (song)
Billboard . Retrieved 2012 - 11 - 22 . Jump up ^ `` Billboard R&B Singles Chart '' . Billboard . Retrieved 2016 - 01 - 27 . Preceded by `` Sixty Minute Man ''
by The Dominoes Billboard Best Selling Retail Rhythm & Blues Records number - one single ( The Five Keys version ) September 22 , 1951 Succeeded by `` Sixty
Minute Man '' by The Dominoes Retrieved from `` https://en.wikipedia.org/w/index.php?title=The_Glory_of_Love_(song)&oldid=814898703 '' Categories : 1936 songs
1951 singles Benny Goodman songs Otis Redding songs Songs written by Billy Hill ( songwriter ) Billboard Hot R&B / Hip - Hop Songs number - one singles Paul
McCartney songs Hidden categories : Articles needing additional references from December 2015 All articles needing additional references Music infoboxes with
deprecated parameters Articles with hAudio microformats Talk Contents About Wikipedia Norsk Edit links This page was last edited on 11 December 2017 , at 15 :
51 . About Wikipedia
</item 14>

<item 15>
The Glory of Love (song)
The Glory of Love ( song ) - wikipedia The Glory of Love ( song ) Jump to : navigation , search This article needs additional citations for verification .
Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( December 2015 ) ( Learn how and
when to remove this template message ) For the song by Peter Cetera , see Glory of Love . `` The Glory of Love '' Single by Benny Goodman Released 1936 Format
78 rpm vinyl Recorded 1936 Genre Pop Songwriter ( s ) Billy Hill Benny Goodman singles chronology `` The Glory of Love ' '' ( 1936 ) The Glory of Love'1936 The
Five Keys singles chronology `` The Glory of Love ' '' ( 1951 ) The Glory of Love'1951 `` Yes Sir , That 's My Baby '' ( 1952 ) Yes Sir , That 's My Baby1952 ``
The Glory of Love '' is a song written by Billy Hill , recorded by Benny Goodman in 1936 , whose version was a number one pop hit .
</item 15>

<item 16>
A French tradition, recorded by Marquise de Créquy, claims Lully wrote “Grand Dieu, sauvez le Roi!” after Louis XIV survived surgery; the story may be a joke.
The melody was supposedly plagiarized by Handel and adopted by Britain as its anthem. Its Latin version, “Domine, Salvum Fac Regem,” served as France’s anthem
until 1792. The Hanoverians allegedly adopted it after Culloden. James Oswald may have
</item 16>

<item 17>
Let My Love Open the Door
Initially , Townshend 's manager despised the track due to it `` not sounding like Townshend , '' and wanted it to be removed from Empty Glass . However , upon
the song 's chart success , his manager called to apologize . Despite the song 's critical and commercial success , Pete Townshend did not consider it one of
his best songs . He told Rolling Stone in an interview that `` Let My Love Open the Door '' was `` just a ditty , '' also claiming that he preferred his minor
US hit `` A Little Is Enough '' from the same album . In 1996 , Townshend released a new version of the song , called `` the E. Cola mix '' , turning the song
into a ballad . This version appeared in different television shows and film soundtracks . Chart performance ( edit ) Weekly charts ( edit ) Chart ( 1980 ) Peak
position Canada RPM 100 5 UK Singles Chart 46 U.S. Billboard Hot 100 9 U.S. Cash Box Top 100 11 Year - end charts ( edit ) Chart ( 1980 ) Rank Canada 35 U.S.
</item 17>

<item 18>
The Glory of Love (song)
In 1951 , R&B vocal group , The Five Keys , had their biggest R&B hit with their version of the song , hitting number one on the R&B chart for four
non-consecutive weeks . Although The Five Keys recording sold a reported million copies pressed recordings are very rare .
</item 18>

<item 19>
“The Glory of Love,” written by Billy Hill, was a 1936 Benny Goodman pop hit. The Five Keys’ 1951 version topped the R&B chart for four nonconsecutive weeks;
Otis Redding’s 1967 cover reached No. 19 R&B and No. 60 on the Hot 100.

Pete Townshend wrote and recorded “Let My Love Open the Door” for his 1980 album *Empty Glass*. It peaked at No. 9
</item 19>

<item 20>
The Glory of Love (song)
Although The Five Keys recording sold a reported million copies pressed recordings are very rare . Contents ( hide ) 1 Charts 1.1 Weekly charts 2 Otis Redding
version 3 Charts 3.1 Weekly charts 4 References Charts ( edit ) Weekly charts ( edit ) Chart ( 1951 ) Peak position US Billboard Hot Rhythm & Blues Songs Otis
Redding version ( edit ) `` The Glory of Love '' Single by Otis Redding from the album The Dock of the Bay B - side `` I 'm Coming Home '' Released 1967 Format
7 '' vinyl Recorded December , 1967 Genre Soul , Pop Length 2 : 38 Label Volt S419 Songwriter ( s ) Billy Hill Producer ( s ) Steve Cropper Otis Redding singles
chronology `` Shake '' ( 1967 ) `` The Glory of Love '' ( 1967 ) `` Tramp '' ( 1967 ) `` Shake '' ( 1967 ) `` The Glory of Love '' ( 1967 ) `` Tramp '' ( 1967 )
In 1967 , Otis Redding recorded a cover version for his 1968 album , The Dock of the Bay .
</item 20>
=== END ITEM id=5a173a7b1d2964ab ===

=== ITEM id=99656bab0831ad3d ===
Gold sentences and facts:
Sentence 0: The Regulatory Reform ( Fire Safety ) Order 2005 ( officially listed as The Regulatory Reform ( Fire Safety ) Order 2005 S.I. 2005 No. 1541 ) is a statutory instrument , applicable only in England and Wales . The Order places the responsibility on individuals within an organisation to carry out risk assessments to identify , manage and reduce the risk of fire . The Order was made into law on 7 June 2005 and came into force on 1 October 2006 .
  Fact 0.0: The Regulatory Reform (Fire Safety) Order 2005 is officially listed as The Regulatory Reform (Fire Safety) Order 2005 S.I. 2005 No. 1541.
  Fact 0.1: The Regulatory Reform (Fire Safety) Order 2005 is a statutory instrument.
  Fact 0.2: The Regulatory Reform (Fire Safety) Order 2005 applies only in England and Wales.
  Fact 0.3: The Regulatory Reform (Fire Safety) Order 2005 places the responsibility on individuals within an organisation to carry out risk assessments.
  Fact 0.4: The risk assessments required by the Regulatory Reform (Fire Safety) Order 2005 identify, manage and reduce the risk of fire.
  Fact 0.5: The Regulatory Reform (Fire Safety) Order 2005 was made into law on 7 June 2005.
  Fact 0.6: The Regulatory Reform (Fire Safety) Order 2005 came into force on 1 October 2006.

Retrieved items:
<item 1>
Indian High Courts Act 1861
2015 National Security Act ( India ) Protection of Women from Domestic Violence Act , 2005 Scheduled Caste and Scheduled Tribe ( Prevention of Atrocities ) Act
, 1989 Education Indian Institutes of Management Act , 2017 Institutes of Technology Act , 1961 National Institutes of Technology Act , 2007 Right of Children
to Free and Compulsory Education Act , 2009 University Grants Commission Act , 1956 Environment Air ( Prevention and Control of Pollution ) Act Biological
Diversity Act , 2002 CAMPA bill Environment Protection Act , 1986 Indian Forest Act , 1927 National Green Tribunal Act Prevention of Cruelty to Animals Act
Protection of Plant Varieties and Farmers ' Rights Act , 2001 Wildlife Protection Act , 1972 Financial Aadhaar ( Targeted Delivery of Financial and other
Subsidies , benefits and services ) Act , 2016 Banking Regulation Act , 1949 Conservation of Foreign Exchange and Prevention of Smuggling Activities Act
Depositories Act The Electricity Act , 2003 Expenditure Tax Act , 1987 Finance Act ( India ) Fiscal Responsibility and Budget Management Act ,
</item 1>

<item 2>
Indian High Courts Act 1861
2005 The Foreigners Act , 1946 Repealed Pre-Independence Age of Consent Act , 1891 Caste Disabilities Removal Act , 1850 Criminal Tribes Act Hindu Widows '
Remarriage Act , 1856 English Education Act 1835 Prevention of Seditious Meetings Act , 1907 Post-Independence Anti-Copying Act , 1992 Foreign Exchange
Regulation Act Gift Tax Act , 1958 Illegal Migrants ( Determination by Tribunal ) Act , 1983 Interest Tax Act , 1974 Maintenance of Internal Security Act
Prevention of Terrorism Act , 2002 Terrorist and Disruptive Activities ( Prevention ) Act The Gold ( Control ) Act , 1968 Wealth Tax Act , 1957 Bills Proposed
Foreign Education Providers Bill , 2013 Geospatial Information Regulation Bill Gujarat Control of Organised Crime Act Marriage Laws Amendment Bill Road
Transport and Safety Bill Uniform civil code Lapsed Judges Assets Bill Women 's Reservation Bill Retrieved from `` https://en.wikipedia.org/w/index.
</item 2>

<item 3>
United Kingdom corporation tax
, HMRC , 2003 . Retrieved 17 April 2007 Jump up ^ Corporation tax reform -- a technical note ( PDF ) Archived 21 February 2007 at the Wayback Machine. , HMRC ,
2004 . Retrieved 17 April 2007 Jump up ^ Finance Act 2002 , HMSO , ISBN 0 - 10 - 542302 - 5 `` Company Taxation Manual '' . HMRC . Retrieved 17 May 2007 . ``
Income and Corporation Taxes Act 1988 '' . HMSO. 1988 . Retrieved 17 May 2007 . `` Taxation of Chargeable Gains Act 1992 '' . HMSO. 1992 . Retrieved 17 May 2007
. `` Capital Allowances Act 2001 '' . HMSO. 2001 . Retrieved 17 May 2007 . Finance Acts ( 1965 -- ) , HMSO .
</item 3>

<item 4>
Indian High Courts Act 1861
1987 Finance Act ( India ) Fiscal Responsibility and Budget Management Act , 2003 Foreign Contribution Regulation Act Foreign Exchange Management Act
Geographical Indications of Goods ( Registration and Protection ) Act , 1999 Government Securities Act , 2006 Indian Contract Act , 1872 Indian Stamp Act , 1899
Insolvency and Bankruptcy Code , 2016 Insurance Act , 1938 Negotiable Instruments Act , 1881 Securities Laws ( Amendment ) Act , 2014 Securitisation and
Reconstruction of Financial Assets and Enforcement of Security Interest Act , 2002 The Competition Act , 2002 The High Denomination Bank Notes ( Demonetisation
) Act , 1978 The Income - tax Act , 1961 Transfer of Property Act 1882 Urban Land ( Ceiling and Regulation ) Act , 1976 Healthcare Central Council of
Homoeopathy Act , 1973 Clinical Establishments ( Registration and Regulation ) Act , 2010 Dentist Act Drugs and Cosmetics Act , 1940 Drugs and Magic Remedies (
Objectionable Advertisements ) Act , 1954 Indian Medical Council Act Mental Health Act , 1987 Narcotic Drugs and Psychotropic Substances Act ,
</item 4>

<item 5>
National Flood Insurance Program
The CBRA enacted a set of maps depicting the John H. Chafee Coastal Barrier Resources System ( CBRS ) in which federal flood insurance is unavailable for new or
significantly improved structures . The National Flood Insurance Reform Act of 1994 codified the Community Rating System ( an incentive program that encourages
communities to exceed the minimal federal requirements for development within floodplains ) within the NFIP . The program was further amended by the Flood
Insurance Reform Act of 2004 , with the goal of reducing `` losses to properties for which repetitive flood insurance claim payments have been made . '' The
Biggert -- Waters Flood Insurance Reform Act of 2012 ( Biggert - Waters ) modified the NFIP . At the conclusion of 2011 , as Congress passed Biggert - Waters ,
the NFIP cumulative debt was over $17 billion . A core principle of Biggert - Waters was to change the NFIP premiums to match actuarial risk - based premiums
that better reflected the expected losses and real risk of flooding . These changes included removing discounts to many policies which were being sold below
actual actuarial risk targets and eliminating `` grandfathering '' of older rates .
</item 5>

<item 6>
Indian High Courts Act 1861
Allied Publishers . 2002 . p. 233 . ISBN 978 - 81 - 7764 - 490 - 6 . ( hide ) Indian legislation Constitution of India ( amendments ) Indian Penal Code Code of
Criminal Procedure , 1973 Acts of the Parliament Ordinance In Force Consumer Real Estate ( Regulation and Development ) Act , 2016 Consumer Protection Act ,
1986 Essential Commodities Act Essential Services Maintenance Act Corruption Benami Transactions ( Prohibition ) Act , 1988 Black Money ( Undisclosed Foreign
Income and Assets ) and Imposition of Tax Act , 2015 Prevention of Corruption Act , 1988 The Lokpal and Lokayuktas Act , 2013 Mines and Minerals ( Development
and Regulation ) Act , 1957 Prevention of Money Laundering Act , 2002 Whistle Blowers Protection Act , 2011 Criminal Armed Forces ( Special Powers ) Act Armed
Forces Tribunal Act , 2007 Arms Act , 1959 Army Act , 1950 Criminal Law ( Amendment ) Act , 2013 Cigarettes and Other Tobacco Products Act Indian Evidence Act
Juvenile Justice ( Care and Protection of Children ) Act ,
</item 6>

<item 7>
United Kingdom corporation tax
In 2002 it introduced a separate 10 % supplementary charge on profits from oil and gas extraction businesses , and Finance Act 2005 contained measures to
accelerate when oil and gas extraction business have to pay tax . Instead of paying their tax in four equal instalments in the seventh , tenth , thirteenth and
sixteenth month after the accounting period starts , they will be required to consolidate their third and fourth payments and pay them in the thirteenth month ,
creating a cash flow advantage for the government. Finance ( No. 2 ) Act 2005 continued measures specifically relating to life assurance companies . When
originally announced ( as Finance ( No. 3 ) Bill 2005 ) Legal & General told the Stock Exchange that £ 300 m had been wiped off its value , and Aviva ( Norwich
Union ) announced that the tax changes would cost its policy holders £ 150 m . Method of charge ( edit ) Powers to collect corporation tax must be passed
annually by parliament , otherwise there is no authority to collect it . The charge for the financial year ( beginning 1 April each year ) is imposed by
successive finance acts .
</item 7>

<item 8>
Electric car
the battery Functional safety means and protection against failures Protection of persons against electrical hazards . Risk of fire ( edit ) Main article : plug
- in electric vehicle fire incidents Frontal crash test of a Volvo C30 DRIVe Electric to assess the safety of the battery pack Lithium - ion batteries may
suffer thermal runaway and cell rupture if overheated or overcharged , and in extreme cases this can lead to combustion . Several plug - in electric vehicle
fire incidents have taken place since the introduction of mass - production plug - in electric vehicles in 2008 . Most of them have been thermal runaway
incidents related to their lithium - ion battery packs , and have involved the Zotye M300 EV , Chevrolet Volt , Fisker Karma , BYD e6 , Dodge Ram 1500 Plug - in
Hybrid , Toyota Prius Plug - in Hybrid , Mitsubishi i - MiEV and Outlander P - HEV . As of November 2013 , four post-crash fires associated with the batteries
of all - electric cars -- involving one BYD e6 and three Tesla Model S cars -- have been reported .
</item 8>

<item 9>
Board of directors
Common law duties of care and skill ( edit ) Traditionally , the level of care and skill which has to be demonstrated by a director has been framed largely with
reference to the non-executive director . In Re City Equitable Fire Insurance Co ( 1925 ) Ch 407 , it was expressed in purely subjective terms , where the court
held that : `` a director need not exhibit in the performance of his duties a greater degree of skill than may reasonably be expected from a person of his
knowledge and experience . '' ( emphasis added ) However , this decision was based firmly in the older notions ( see above ) that prevailed at the time as to
the mode of corporate decision making , and effective control residing in the shareholders ; if they elected and put up with an incompetent decision maker ,
they should not have recourse to complain . However , a more modern approach has since developed , and in Dorchester Finance Co Ltd v Stebbing ( 1989 ) BCLC 498
the court held that the rule in Equitable Fire related only to skill , and not to diligence . With respect to diligence , what was required was : `` such care
as an ordinary man might be expected to take on his own behalf . ''
</item 9>

<item 10>
Regulatory Reform (Fire Safety) Order 2005
Fire safety risk assessment : animal premises and stables Fire safety risk assessment : means of escape for disabled people Fire safety risk assessment : open -
air events and venues Fire safety risk assessment : transport premises and facilities Fire safety risk assessment : healthcare premises Fire safety risk
assessment : residential care premises Fire safety risk assessment : theatres , cinemas and similar premises Making your premises safe from fire Fire safety
risk assessment : 5 - step checklist Fire safety risk assessment : factories and warehouses Fire safety risk assessment : large places of assembly Fire safety
risk assessment : small and medium places of assembly Fire safety risk assessment : educational premises Fire safety risk assessment : sleeping accommodation
Fire safety risk assessment : offices and shops See also ( edit ) Fire services in the United Kingdom References ( edit ) Jump up ^ The Regulatory Reform ( Fire
Safety ) Order 2005 , England & Wales Retrieved on 20 March 2014 Jump up ^ The Regulatory Reform ( Fire Safety ) Order 2005 , England & Wales Retrieved on 20
march 2014 Jump up ^ Fire safety law and guidance documents for business Retrieved on 20 march 2014 External links ( edit ) The Regulatory Reform ( Fire Safety
) Order 2005 Retrieved from `` https://en.
</item 10>

<item 11>
United Kingdom corporation tax
Finance Acts ( 1965 -- ) , HMSO . From 1998 onwards , consolidation took place , into the Income and Corporation Taxes Act 1988 , the Taxation of Chargeable
Gains Act and the Capital Allowances Act 2001 . `` Reform of corporation tax -- A consultation document '' ( PDF ) . Inland Revenue ( now HMRC ) , and HM
Treasury . August 2002 . Archived from the original ( PDF ) on 6 February 2007 . Retrieved 17 May 2007 . `` Corporation tax reform -- A consultation document ''
( PDF ) . Inland Revenue ( now HMRC ) , and HM Treasury . August 2003 . Archived from the original ( PDF ) on 12 April 2007 . Retrieved 17 May 2007 . ``
Corporation tax reform -- Technical note '' ( PDF ) . Inland Revenue ( now HMRC ) . December 2004 . Archived from the original ( PDF ) on 21 February 2007 .
Retrieved 17 May 2007 . `` Key economic events 1955 -- 1979 '' .
</item 11>

<item 12>
United Kingdom corporation tax
^ Jump up to : `` Finance Act 1965 ( c. 25 ) , from UK Statute Law Database '' . UK Statutory Publications Office , Ministry of Justice . Retrieved 9 May 2007 .
Jump up ^ Tax Law Rewrite Archived 18 April 2006 at the Wayback Machine. , Her Majesty 's Revenue and Customs ( HMRC ) . Retrieved 17 April 2007 Jump up ^ ( 1 )
Income and Corporation Taxes Act 1988 ( c. 1 ) , Office of Public Sector Information , responsible for the operation of Her Majesty 's Stationery Office ( HMSO
) , ISBN 0 - 10 - 540188 - 9 Jump up ^ Most income tax rules have been rewritten in the Income Tax ( Earnings and Pensions ) Act 2003 , Income Tax ( Trading and
Other Income ) Act 2005 , and Income Tax Act 2007 . ^ Jump up to : Rates of Corporation Tax ( PDF ) Archived 9 June 2007 at the Wayback Machine. , HMRC .
</item 12>

<item 13>
National Flood Insurance Program
In January 2014 , the United States Senate passed the Homeowner Flood Insurance Affordability Act of 2014 ( S. 1926 ; 113th Congress ) . This bill changed the
process used to alter subsidized premiums and reinstated grandfathering of lower rates ; effectively delaying the increases in flood insurance premiums to
obtain risk - based premiums under Biggert - Waters and spreading the cost of the lost premiums over all of the remaining policy holders . The National Flood
Insurance Program was $24 billion in debt at the beginning of 2014 as a result of Hurricanes Katrina , Rita and Sandy . The passage of the HFIAA described above
has concerned insurance and environmental observers that the delay in implementation of actuarial rates will leave taxpayers exposed to additional losses .
Floodplain status determination appeals and changes ( edit ) Letter of Map Amendment ( edit ) Insufficient map topographic detail or accuracy can result in the
unwarranted determination of Special Flood Hazard Area ( SFHA ) . An application for a Letter of Map Amendment ( LOMA ) uses an Elevation Certificate ( prepared
by a Registered Land Surveyor or Registered Professional Engineer ) to ask FEMA to remove the flood insurance requirement on individual properties .
</item 13>

<item 14>
United Kingdom corporation tax
Retrieved 13 April 2007 Jump up ^ Finance Act 1993 ( c. 34 ) , HMSO , ISBN 0 - 10 - 543493 - 0 Retrieved on 9 May 2007 Jump up ^ Finance Act 1994 , HMSO , ISBN
0 - 10 - 540994 - 4 Retrieved on 9 May 2007 Jump up ^ Finance Act 1996 , HMSO , ISBN 0 - 10 - 540896 - 4 Retrieved on 9 May 2007 Jump up ^ Finance Act 1997 ,
HMSO , ISBN 0 - 10 - 541697 - 5 Retrieved on 9 May 2007 ^ Jump up to : Finance Act 1998 , HMSO , ISBN 0 - 10 - 543698 - 4 Retrieved on 9 May 2007 Jump up ^
Company Taxation Manual CTM40750 -- Particular bodies : Lloyd 's underwriting agents , HMRC .
</item 14>

<item 15>
Regulatory Reform (Fire Safety) Order 2005
Regulatory Reform ( Fire Safety ) Order 2005 - wikipedia Regulatory Reform ( Fire Safety ) Order 2005 Jump to : navigation , search The Regulatory Reform ( Fire
Safety ) Order 2005 ( officially listed as The Regulatory Reform ( Fire Safety ) Order 2005 S.I. 2005 No. 1541 ) is a statutory instrument , applicable only in
England and Wales . The Order places the responsibility on individuals within an organisation to carry out risk assessments to identify , manage and reduce the
risk of fire . The Order was made into law on 7 June 2005 and came into force on 1 October 2006 . Guidance for Businesses and Organisation is available in the
form of 16 Government Published documents , with general guidance , a 5 - Step Checklist and 12 documents pertaining specifically to a particular type of
business premises . It does not normally apply to domestic premises . Contents ( hide ) 1 Guides 2 See also 3 References 4 External links Guides ( edit ) The
guides available are Do you have paying guests ?
</item 15>

<item 16>
United Kingdom corporation tax
In March 2001 , the government published a technical note A Review of Small Business Taxation , which considered simplification of corporation tax for small
companies through the closer alignment of their profits for tax purposes with those reported in their accounts . In July of that year , the government also
published a consultation document , Large Business Taxation : the Government 's strategy and corporate tax reforms . It set out the strategy for modernising
corporate taxes and proposals for relief for capital gains on substantial shareholdings held by companies . In August 2002 , Reform of corporation tax -- A
consultation document was published , outlining initial proposals for the abolition of the Schedular system . This was followed up in August 2003 by Corporation
tax reform -- A consultation document , which further discussed the possible abolition of the Schedular system , and also whether the capital allowances ( tax
depreciation ) system should be abolished . It also made proposals that were ultimately enacted in Finance Act 2004 . ( The first two of these listed below were
in response to threats to the UK tax base arising from recent European Court of Justice judgments . ) The changes were to : Introduction of transfer pricing
rules for UK - to - UK transactions .
</item 16>

<item 17>
Stand-your-ground law
The law was introduced in response to DPP v. Padraig Nally . A person who uses such force as is permitted by section 2 in the circumstances referred to in that
section shall not be liable in tort with respect to any injury , loss or damage arising from the use of such force . The force used is only such as is
reasonable in the circumstances as he or she believes them to be -- ( i ) to protect himself or herself or another person present in the dwelling from injury ,
assault , detention or death caused by a criminal act , ( ii ) to protect his or her property or the property of another person from appropriation , destruction
or damage caused by a criminal act , or ( iii ) to prevent the commission of a crime or to effect , or assist in effecting , a lawful arrest . It does not
matter whether the person using the force had a safe and practicable opportunity to retreat from the dwelling before using the force concerned . This law does
not apply to force used against a member of An Garda Siochána ( Irish Police ) or anyone assisting them , or a person lawfully performing a function authorised
by or under any enactment .
</item 17>

<item 18>
Central London Property Trust Ltd v High Trees House Ltd
In my opinion , the time has now come for the validity of such a promise to be recognized . The logical consequence , no doubt is that a promise to accept a
smaller sum in discharge of a larger sum , if acted upon , is binding notwithstanding the absence of consideration : and if the fusion of law and equity leads
to this result , so much the better . That aspect was not considered in Foakes v. Beer ( 1884 ) 9 App . Cas. 605 . At this time of day however , when law and
equity have been joined together for over seventy years , principles must be reconsidered in the light of their combined effect . It is to be noticed that in
the Sixth Interim Report of the Law Revision Committee , pars. 35 , 40 , it is recommended that such a promise as that to which I have referred should be
enforceable in law even though no consideration for it has been given by the promisee . It seems to me that , to the extent I have mentioned , that result has
now been achieved by the decisions of the courts .
</item 18>

<item 19>
Regulatory Reform (Fire Safety) Order 2005
wikipedia.org/w/index.php?title=Regulatory_Reform_(Fire_Safety)_Order_2005&oldid=636696481 '' Categories : Fire and rescue in the United Kingdom Statutory
Instruments of the United Kingdom 2005 in British law Talk Contents About Wikipedia Add links This page was last edited on 5 December 2014 , at 01 : 52 . Text
is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 19>

<item 20>
Indian High Courts Act 1861
1994 The Prohibition of Child Marriage Act , 2006 The Scheduled Tribes and Other Traditional Forest Dwellers ( Recognition of Forest Rights ) Act , 2006 Street
Vendors Act , 2014 State Laws Anti-Superstition and Black Magic Act The Bombay Prohibition Act , 1949 Bombay Prohibition ( Gujarat Amendment ) 2009 Chhattisgarh
Food Security Act , 2012 Maharashtra Control of Organised Crime Act The Gujarat Local Authorities Laws ( Amendment ) Bill , 2009 Puducherry Prevention of
Anti-Social Activities Act State Reorganisation Andhra Pradesh Reorganisation Act , 2014 Bihar Reorganisation Act , 2000 Madhya Pradesh Reorganisation Act ,
2000 Punjab Reorganisation Act , 1966 States Reorganisation Act , 1956 Uttar Pradesh Reorganisation Act , 2000 Terrorism Unlawful Activities ( Prevention ) Act
Transport Aircraft Act Motor Vehicles Act , 1988 National Waterways Act , 2016 Inland Vessels Act Metro Railways Act , 1978 Metro Railway Act , 2002
Organisation / Body Chartered Accountants Act , 1949 Companies Act 2013 Gram Nyayalayas Act ,
</item 20>
=== END ITEM id=99656bab0831ad3d ===

=== ITEM id=852366142773896e ===
Gold sentences and facts:
Sentence 0: `` It Ai n't Me '' is a song by Norwegian DJ Kygo and American singer Selena Gomez . It was released by Interscope Records , Sony and Ultra on 17 February 2017 as the lead single from Kygo 's first EP , Stargazing . The song was written by Kygo , Gomez , Andrew Watt , Brian Lee and Ali Tamposi . It was produced by Kygo , Watt , Ben Rice and Louis Bell . A dance - pop , electropop and tropical house song , `` It Ai n't Me '' comprises an acoustic guitar line , and a build - drop arrangement in its chorus featuring pulsing piano notes , bass , synthesizers , finger - snap claps and pan flute melodies . Gomez sings the track in a husky tone , while in the chorus her vocals are reduced to recurring syllables . The lyrics are nostalgic and narrate a past relationship ruined by alcoholism and partying too often .
  Fact 0.0: 'It Ai n't Me' is a song by Norwegian DJ Kygo and American singer Selena Gomez.
  Fact 0.1: 'It Ai n't Me' was released by Interscope Records, Sony and Ultra on 17 February 2017.
  Fact 0.2: 'It Ai n't Me' was the lead single from Kygo's first EP, Stargazing.
  Fact 0.3: 'It Ai n't Me' was written by Kygo, Selena Gomez, Andrew Watt, Brian Lee and Ali Tamposi.
  Fact 0.4: 'It Ai n't Me' was produced by Kygo, Andrew Watt, Ben Rice and Louis Bell.
  Fact 0.5: 'It Ai n't Me' is a dance-pop, electropop and tropical house song.
  Fact 0.6: 'It Ai n't Me' comprises an acoustic guitar line.
  Fact 0.7: 'It Ai n't Me' has a build-drop arrangement in its chorus.
  Fact 0.8: The chorus of 'It Ai n't Me' features pulsing piano notes, bass, synthesizers, finger-snap claps and pan flute melodies.
  Fact 0.9: Selena Gomez sings the track in a husky tone.
  Fact 0.10: In the chorus of 'It Ai n't Me', Selena Gomez's vocals are reduced to recurring syllables.
  Fact 0.11: The lyrics of 'It Ai n't Me' are nostalgic.
  Fact 0.12: The lyrics of 'It Ai n't Me' narrate a past relationship ruined by alcoholism and partying too often.

Retrieved items:
<item 1>
It Ain't Me
Enter It Ai n't Me in the search field and then press Enter . Jump up ^ `` American single certifications -- Kygo & Selena Gomez -- It Ai n't Me '' . Recording
Industry Association of America . Retrieved 7 June 2017 . If necessary , click Advanced , then click Format , then select Single , then click SEARCH Jump up ^
`` Kygo & Selena Gomez - It Ai n't Me RadioDate '' . Radioairplay.fm. 16 February 2017 . Retrieved 9 September 2017 . Jump up ^ ( 1 ) Jump up ^ `` BBC - Radio 1
- Playlist '' . BBC Radio 1 . 17 March 2017 . Archived from the original on 18 March 2017 . Retrieved 21 June 2017 . Jump up ^ `` Music Meeting for March 28 ''
. Play IGA . Archived from the original on 28 March 2017 . External links ( edit ) Lyrics of this song at MetroLyrics Kygo Discography Studio albums Cloud Nine
( 2016 ) Kids in Love ( 2017 ) EPs Stargazing ( 2017
</item 1>

<item 2>
It Ain't Me
For the Bob Dylan song , see It Ai n't Me , Babe . `` It Ai n't Me '' Single by Kygo and Selena Gomez from the EP Stargazing Released 17 February 2017 Format
Digital download Recorded 2016 Genre Dance - pop electropop tropical house Length 3 : 40 Label Interscope Sony Ultra Songwriter ( s ) Kyrre Gørvell - Dahll
Selena Gomez Andrew Wotman Brian Lee Ali Tamposi Producer ( s ) Kygo Andrew Watt Ben Rice Louis Bell Kygo singles chronology `` Carry Me '' ( 2016 ) `` It Ai
n't Me '' ( 2017 ) `` First Time '' ( 2017 ) Selena Gomez singles chronology `` Trust Nobody '' ( 2016 ) Trust Nobody 2016 `` It Ai n't Me '' ( 2017 ) It Ai n't
Me2017 `` Bad Liar '' ( 2017 ) Bad Liar 2017 Music video `` It Ai n't Me '' on YouTube `` It Ai n't Me '' is a song by Norwegian DJ Kygo and American singer
Selena Gomez .
</item 2>

<item 3>
It Ain't Me
000 United States ( RIAA ) Platinum 1,000,000 sales figures based on certification alone shipments figures based on certification alone sales + streaming
figures based on certification alone Release history ( edit ) Region Date Version Format Label Ref . Italy 16 February 2017 Original Contemporary hit radio Sony
Various 17 February 2017 Single Digital download Sony Ultra United States 28 February 2017 Original Mainstream radio Ultra 7 March 2017 Rhythmic radio Sony
Ultra United Kingdom 17 March 2017 Contemporary hit radio United States 28 March 2017 Hot adult contemporary Various 7 April 2017 Tiësto 's AFTR : HRS Remix
Digital download References ( edit ) Jump up ^ https://www.pandora.com/artist/kygo-and-selena-gomez/it-aint-me-single/it-aint-me/TR9c9kdKhgc9Xcm ^ Jump up to :
Bein , Kat ( 23 February 2017 ) . `` Selena Gomez Is ' an Old Soul With a Beautiful Baby Face , ' Says ' It Ai n't Me ' Songwriter '' . Billboard . Retrieved 24
February 2016 .
</item 3>

<item 4>
It Ain't Me
The song carries a calm tone and a drop common in tropical house music , but is complimented by an equal measure of electronic and pop rock elements . The track
starts with a folk - like acoustic guitar riff . It is followed immediately by Gomez singing the first verse in a husky tone . As the song develops , a steady
bass and synthesizers are heard . The production is subtle and varied with finger snaps sometimes being louder than the kick drum , and the guitar riff and
piano notes alternating in and out . In the chorus , Gomez is accompanied by background vocals that pertain to the sound of a choir . `` It Ai n't Me '' A 21 -
second sound sample from `` It Ai n't Me '' featuring the chorus to the start of the drop which Gomez sings accompanied by backing vocals , piano notes , a
guitar riff , and vocal effects . Problems playing this file ? See media help . The chorus has a new melodic arrangement and a crescendo . It is ensued by chord
- buoyed builds and drops comprising finger snaps and pan flute melodies . The same synthesizers from the verses are repeated with a piano in the background .
</item 4>

<item 5>
It Ain't Me
hollywoodlife.com. 24 April 2017 . Retrieved 26 April 2017 . Jump up ^ `` The Bold Type Official Music Guide Season 1 '' . Freeform . Retrieved September 7 ,
2017 . ^ Jump up to : `` It Ai n't Me -- Single by Kygo & Selena Gomez on Apple Music '' . iTunes , Apple Music . February 17 , 2017 . ^ Jump up to : `` It Ai
n't Me ( Tiësto 's AFTR : HRS Remix ) -- Single by Kygo & Selena Gomez on Apple Music '' . iTunes , Apple Music . April 7 , 2017 . Jump up ^ `` It Ai n't Me ''
( in French ) . Qobuz . Retrieved 19 February 2017 . Jump up ^ `` Australian-charts.com -- Kygo & Selena Gomez -- It Ai n't Me '' . ARIA Top 50 Singles .
Retrieved 10 March 2017 .
</item 5>

<item 6>
It Ain't Me
Gomez first teased the single with two Instagram stories on 3 February 2017 . The first teaser showed a half - profile of the singer with a black `` X '' over
her mouth as a 10 - second snippet plays with the lyrics , `` I had a dream / we were back to 17 / summer nights and liberties / never growing up , '' while the
second teaser was a snippet of the song 's beat . Gomez later revealed the single 's cover art and release date on Instagram on 13 February 2017 , and shared
three teasers of the song on Snapchat the following day . `` It Ai n't Me '' was released for digital download by Interscope , Sony and Ultra Music on 17
February 2017 as the first single from Kygo 's upcoming second studio album . Interscope was the primary label since it is Gomez 's label . A remix of the song
featuring actor Vin Diesel was released on Facebook on 18 February 2017 . `` It Ai n't Me '' was sent to contemporary hit radio in the US on 28 February 2017 .
</item 6>

<item 7>
It Ain't Me
'' Featured singles `` I Want You to Know '' `` We Do n't Talk Anymore '' `` Hands '' `` Trust Nobody '' Promotional singles `` Tell Me Something I Do n't Know
'' `` Magic '' `` Whoa Oh ! '' ( remix ) `` Send It On '' `` Shake It Up '' `` Me & the Rhythm '' Other charted songs `` One and the Same '' `` Birthday '' ``
Stars Dance '' `` Sober '' `` Me & My Girls '' Other songs `` Like a Champion '' `` Forget Forever '' `` Revival '' `` Only You '' Concert tours Stars Dance
Tour Revival Tour Related articles Selena Gomez & the Scene Francia Raisa Retrieved from ``
https://en.wikipedia.org/w/index.php?title=It_Ain%27t_Me&oldid=837863799 '' Categories : 2017 singles 2017 songs Kygo songs Selena Gomez songs Sony Music
Entertainment singles Songs written by Kygo Songs written by Selena Gomez Songs written by Ali Tamposi Ultra Music singles Number - one singles in Norway Songs
written by Andrew Watt ( musician ) Songs written by Brian Lee ( songwriter ) Songs about alcohol Tropical house songs Interscope Records singles Hidden
categories :
</item 7>

<item 8>
It Ain't Me
by Brian Lee ( songwriter ) Songs about alcohol Tropical house songs Interscope Records singles Hidden categories : CS1 Norwegian - language sources ( no )
Pages containing links to subscription - only content CS1 French - language sources ( fr ) CS1 Spanish - language sources ( es ) CS1 Japanese - language sources
( ja ) CS1 Turkish - language sources ( tr ) CS1 German - language sources ( de ) CS1 Italian - language sources ( it ) CS1 Polish - language sources ( pl ) CS1
Swedish - language sources ( sv ) CS1 Portuguese - language sources ( pt ) All articles lacking reliable references Articles lacking reliable references from
January 2017 Use dmy dates from February 2017 Music infoboxes with deprecated parameters Articles with hAudio microformats Pages using div col with deprecated
parameters Singlechart usages for Australia Singlechart usages for Austria Singlechart usages for Flanders Singlechart usages for Wallonia Singlechart usages
for Billboardcanadachrtop40 Singlechart called without song Singlechart usages for Billboardcanadahotac Singlechart usages for Czech Republic Singlechart called
without artist Singlechart usages for Czechdigital Singlechart usages for Denmark Singlechart usages for Finland Singlechart usages
</item 8>

<item 9>
It Ain't Me
It Ai n't Me - wikipedia It Ai n't Me Jump to : navigation , search This article is about the Kygo and Selena Gomez song . For the Bob Dylan song , see It Ai
n't Me , Babe .
</item 9>

<item 10>
It Ain't Me
According to Tamposi , the producers brought the song to life . The three songwriters would usually spend several months pitching their songs to different
singers , but with `` It Ai n't Me '' Gomez heard it about a month afterward and recorded it a few days later . Tamposi was called back for the vocal sessions
with Gomez where they shared a similar emotional vision for `` It Ai n't Me '' , basing it on their own personal experiences . Recalling the sessions , Tamposi
said she was impressed with Gomez 's involvement and the ideas she came up with for the song . Music and lyrics ( edit ) A dance - pop , electropop and tropical
house song , `` It Ai n't Me '' is composed in the key of C Major and is set in the time signature of alla breve at a tempo of 100 beats per minute . Gomez 's
vocal range spawns from the low note G to the high note E , while the music follows the chord progression of Am -- C -- F -- C -- F -- C -- G. While the piano
later in the song plays in a Chord Progression of : Am -- C -- G -- F -- Am -- C -- G .
</item 10>

<item 11>
It Ain't Me
Kygo and Shear suggested that they continue working on the song . After Kygo and Shear had left , Tamposi told Watt and Lee to play guitar and `` Fleetwood Mac
it '' , spawning a 45 - minute jam session as well as the demo of `` It Ai n't Me '' , a simple acoustic guitar recording with Tamposi on vocals . Watt , Lee
and Tamposi then asked Kygo to return to their studio to hear `` It Ai n't Me '' for a second time . Tamposi recalled , `` When they pushed the space bar to
play the song , ( Kygo ) went from this very sweet , polite , charming young man to this super-human producer guy . I was watching his eyes go back , left and
right , just mapping out how he envisioned the production of the song . He was extremely excited '' . Lee and Tamposi then left for Kygo and Watt to work on the
production where they followed the melodies and message of the demo . According to Tamposi , the producers brought the song to life .
</item 11>

<item 12>
It Ain't Me
Number One . Archived from the original on 10 July 2017 . Retrieved 10 July 2017 . Jump up ^ `` Official Singles Chart Top 100 '' . Official Charts Company .
Retrieved 4 March 2017 . Jump up ^ `` Official Dance Singles Chart Top 40 '' . Official Charts Company . Retrieved 25 February 2017 . Jump up ^ `` Hot 100 :
Kygo & Selena Gomez ' `` It Ai n't Me '' Enters Top 10 `` . 1 May 2017 . Retrieved 1 November 2017 . Jump up ^ `` Billboard Hot 100 : The Week of April 29 ,
2017 '' . Billboard . Retrieved 18 April 2017 . Jump up ^ `` Adult Contemporary : The Week of July 8 , 2017 '' . Billboard . Retrieved 27 June 2017 . Jump up ^
`` Adult Pop Songs : The Week of June 24 , 2017 '' . Billboard . Retrieved 13 June 2017 .
</item 12>

<item 13>
It Ain't Me
`` It Ai n't Me '' debuted at number nine on the UK Singles Chart with first - week sales of 31,380 units , giving Kygo his second top 10 single ( after ``
Firestone '' ) in the UK and Gomez her third ( after `` Naturally '' and `` Come & Get It '' ) . It rose to number seven in its second week , selling 33,466
units . In Australia , `` It Ai n't Me '' debuted at number nine on the ARIA Singles Chart becoming both Kygo and Gomez 's first top 10 debut and highest -
charting single in the country , as well as Kygo 's second top 10 entry after `` Firestone '' and Gomez 's third following `` Good for You '' and `` We Do n't
Talk Anymore '' . Music Video ( edit ) A music video , directed by Philip R. Lopez , was released on 24 April 2017 on Kygo 's official Vevo channel . The video
revolves around a couple involved in a motorcycle accident . The boyfriend is rendered comatose . The video depicts the boyfriend 's unconscious state , with
the girlfriend dancing and singing by his bedside at the hospital .
</item 13>

<item 14>
It Ain't Me
Usage in Media ( edit ) The song is featured in tenth episode of the television series The Bold Type . Track listing ( edit ) Digital download `` It Ai n't Me
'' -- 3 : 40 Digital download -- Tiësto 's AFTR : HRS Remix `` It Ai n't Me '' ( Tiësto 's AFTR : HRS Remix ) -- 3 : 12 Credits and personnel ( edit ) Credits
adapted from Qobuz . Kygo -- composer , producer Selena Gomez -- composer , vocals Andrew Watt -- guitar , producer , vocal producer , composer , songwriter
Brian Lee -- composer , songwriter Ali Tamposi -- composer , songwriter Tom Coyne -- mastering engineer Serban Ghenea -- mixing engineer Ben Rice -- vocal
producer Louis Bell -- vocal producer Charts ( edit ) Weekly charts ( edit ) Chart ( 2017 ) Peak position Australia ( ARIA ) Austria ( Ö3 Austria Top 40 )
Belgium ( Ultratop 50 Flanders ) Belgium ( Ultratop 50 Wallonia ) Canada ( Canadian Hot 100 ) Canada CHR / Top 40 ( Billboard ) Canada Hot AC ( Billboard ) 6
Colombia ( Monitor Latino Anglo ) Croatia ( HRT ) Czech Republic (
</item 14>

<item 15>
It Ain't Me
It was released by Interscope Records , Sony and Ultra on 17 February 2017 as the lead single from Kygo 's first EP , Stargazing . The song was written by Kygo
, Gomez , Andrew Watt , Brian Lee and Ali Tamposi . It was produced by Kygo , Watt , Ben Rice and Louis Bell . A dance - pop , electropop and tropical house
song , `` It Ai n't Me '' comprises an acoustic guitar line , and a build - drop arrangement in its chorus featuring pulsing piano notes , bass , synthesizers ,
finger - snap claps and pan flute melodies . Gomez sings the track in a husky tone , while in the chorus her vocals are reduced to recurring syllables . The
lyrics are nostalgic and narrate a past relationship ruined by alcoholism and partying too often . In addition to reaching number one in Croatia , Lebanon , and
Norway , the song attained a top five peak in Australia , Austria , Belgium , Canada , the Czech Republic , Denmark , Finland , France , Germany , Greece ,
Hungary , Ireland , the Netherlands , New Zealand , Poland , Portugal , Slovakia , Sweden and Switzerland .
</item 15>

<item 16>
It Ain't Me
It also reached the top 10 in Italy , Spain , the United Kingdom and the United States . Contents ( hide ) 1 Writing and recording 2 Music and lyrics 3 Release
4 Critical reception 5 Chart performance 6 Music video 7 Usage in media 8 Track listing 9 Credits and personnel 10 Charts 10.1 Weekly charts 10.2 Year - end
charts 11 Certifications 12 Release history 13 References 14 External links Writing and Recording ( edit ) The lyrics of `` It Ai n't Me '' were written by
Andrew Watt , Brian Lee and Ali Tamposi . With Watt previously working with Kygo , the DJ 's manager Myles Shear contacted Watt for a session with Kygo which
Watt also facilitated for Lee and Tamposi . During their session for `` It Ai n't Me '' , they initially found the track very poor , but were trying to salvage
it . Kygo and Shear suggested that they continue working on the song .
</item 16>

<item 17>
It Ain't Me
Critical reception ( edit ) `` It Ai n't Me '' received positive reviews from music critics . Matt Medved of Billboard magazine regarded it as one of Gomez 's
most mature - sounding releases and appreciated Kygo 's usage of her vocals , adding that the song showed both collaborators ' `` best sides '' . Similarly ,
Alexia Hernandez of Entertainment Weekly deemed it `` perhaps her most mature tune to date '' . In The New York Times , Jon Pareles described the track as a ``
righteous kiss - off '' , complimenting the subtle and varied production . Pedro Pincay of Vibe magazine said Kygo and Gomez `` cooked up something special '' .
Kat Bein of Billboard magazine placed `` It Ai n't Me '' at number one in her list of ten best Kygo songs , writing that Gomez 's `` powerful and strong ''
vocals took `` Kygo 's collaborative vocal game to a whole new level '' and the chorus arrangement brought `` a certain edginess new to Kygo 's catalogue '' ,
concluding that the song showed growth and `` maybe heralds a new era of Kygo 's sound '' .
</item 17>

<item 18>
It Ain't Me
The same synthesizers from the verses are repeated with a piano in the background . Gomez 's vocals in the drop are reduced to syllables from her verses such as
a recurring `` whiskey neat '' and are accompanied by percussion instruments . `` It Ai n't Me '' is a breakup song with a theme of nostalgia . The lyrics are
about standing up for yourself in the face of a toxic relationship . Gomez narrates the regret of a previous relationship ruined by her former lover 's habits
of drinking and partying too often . The lyrics specifically address alcohol abuse , a type of alcoholism . Tamposi explained that `` It Ai n't Me '' is about a
woman finding the strength to walk away from a toxic relationship despite the pressure she receives from society to stand by her man . Although the lyrics are
sombre , the song has a distinctly uplifting and empowering sound . Release ( edit ) In early February 2017 , `` It Ai n't Me '' was registered on the American
Society of Composers , Authors and Publishers ( ASCAP ) database . Gomez first teased the single with two Instagram stories on 3 February 2017 .
</item 18>

<item 19>
It Ain't Me
The Straits Times . Retrieved 1 November 2017 . ^ Jump up to : Trust , Gary ( 1 March 2017 ) . `` Hot 100 Chart Moves : Selena Gomez & Kygo Soar With ' It Ai
n't Me ' '' . Billboard . Retrieved 5 March 2017 . Jump up ^ `` Kygo & Selena Gomez ' It Ai n't Me ' Sheet Music In A Minor '' . Musicnotes.com . Retrieved 27
February 2017 . ^ Jump up to : Pan , Kevin ( 16 February 2017 ) . `` Kygo releases first new single in months '' . The Post . Retrieved 19 February 2017 . Jump
up ^ DeVille , Chris ( 16 February 2017 ) . `` Bebe Rexha Is One More Hit Away From Becoming A Household Name '' . Stereogum . Retrieved 19 February 2017 . ^
Jump up to : Parles , Jon ; Caramanica , Jon ( 17 February 2017 ) .
</item 19>

<item 20>
It Ain't Me
Chart performance ( edit ) In the US , `` It Ai n't Me '' debuted at number 93 on the Billboard Hot 100 , selling 19,000 copies and accumulating 1.7 million
streams in its first day . Following its first full week of tracking , the song climbed to number 12 , aided by sales of 67,000 copies , 15.5 million streams
and a 19 million airplay audience . `` It Ai n't Me '' became Kygo 's highest - charting single in the US , surpassing the number 92 peak of his 2014 single ``
Firestone '' , and marked Gomez 's seventh top 10 entry in less than four years , continuing her `` chart hot streak '' according to Gary Trust of Billboard
magazine . As of May 2017 , the song has sold 484,000 copies in the United States . It peaked at number 10 making it Kygo 's first top 10 and Gomez 's seventh
top 10 overall .
</item 20>
=== END ITEM id=852366142773896e ===
