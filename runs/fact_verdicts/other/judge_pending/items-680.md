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

=== ITEM id=bd5ea314f5fe4d2b ===
Gold sentences and facts:
Sentence 0: "Quiet in Heaven"/"Song of Liberty" is a double A-side single, and is the only official release, by Faith No Man (stylised as Faith•No Man•), before the majority of their members quit and formed Faith No More.
  Fact 0.0: "Quiet in Heaven" / "Song of Liberty" is a double A-side single.
  Fact 0.1: "Quiet in Heaven" / "Song of Liberty" is the only official release by Faith No Man.
  Fact 0.2: Faith No Man is stylised as Faith•No Man•.
  Fact 0.3: The single was released before the majority of Faith No Man's members quit.
  Fact 0.4: After the majority of Faith No Man's members quit, they formed Faith No More.
Sentence 1:  Before settling on their current name in 1982, the band performed under the names Sharp Young Men and later Faith No Man.
  Fact 1.0: The band settled on its current name in 1982.
  Fact 1.1: Before settling on its current name in 1982, the band performed under the name Sharp Young Men.
  Fact 1.2: The band later performed under the name Faith No Man.

Retrieved items:
<item 1>
Reverie (Cherie Currie album)
Reverie is the third full-length studio album by Cherie Currie.

 Released on iTunes March 16, 2015.

 Cherie released the CD version of this album June 5, 2015 on her eBay page cheriecurriedirect.

 There is a 35-year gap between Cherie's last full-length studio album, 1980's Messin' with the Boys (with Marie Currie), and 2015's Reverie.

 This is last studio album Kim Fowley produced before his death.

 Kim helped Cherie release this album to make amends with her after all the money he swindled her out of when she was in the Runaways and for releasing her and
Marie's music on Young and Wild without their approval.

 After Kim's death Cherie's son, Jake Hays, took over producing.
</item 1>

<item 2>
Hoarse &amp; Roaring
Hoarse & Roaring is the debut full-length album by neofolk band Parlor Hawk, released in 2010 on Northplatte Records.

 The album was produced by Joshua James and featured Neon Trees bassist Branden Campbell on each track (except "Saddest Song") as well as Fictionist member
Stuart Maxfield on the tracks "14 Years" and "Home".

 It was mixed by Todd Burke (Ben Harper, Jack Johnson) and mastered by Reuben Cohen (Edward Sharpe & The Magnetic Zeros, Bruno Mars).
</item 2>

<item 3>
The V.I.P.s (band)
That album was published in 1967 on Liberty Records and contained only five songs from two minutes to more than 15 minutes of psychedelic and almost meditative
state kind of music.
</item 3>

<item 4>
Yorktown Heights (album)
Yorktown Heights was the only solo album by Feeder frontman Grant Nicholas.

 The album was released on 11 August 2014 in the United Kingdom and recorded during 2013, being a year after Nicholas announced at Feeder's final show of 2012
at the Brixton Academy that the band would be taking a break.

 It was with the first airplay of ""Soul Mates"" on the BBC Radio 2 show "The Dermot O'Leary Show" on 31 May 2014, that Grant's solo career made its radio
debut.
</item 4>

<item 5>
Million Dollar Quartet
"Million Dollar Quartet" is a recording of an impromptu jam session involving Elvis Presley, Jerry Lee Lewis, Carl Perkins, and Johnny Cash made on December 4,
1956, at the Sun Record Studios in Memphis, Tennessee.

 An article about the session was published in the "Memphis Press-Scimitar" under the title "Million Dollar Quartet".

 The recording was first released in Europe in 1981 as "The Million Dollar Quartet" with 17 tracks.

 A few years later more tracks were discovered and released as "The Complete Million Dollar Session".

 In 1990, the recordings were released in the United States as "Elvis Presley - The Million Dollar Quartet".

 This session is considered a seminal moment in rock and roll.
</item 5>

<item 6>
Streets of Heaven (song)
"Streets of Heaven" is a song co-written and recorded by Australian country music artist Sherrié Austin.

 It was released in June 2003 as the first single and title track from her album "Streets of Heaven".

 Austin wrote the song with Paul Duncan and Al Kasha.
</item 6>

<item 7>
Quiet Riot 10
Quiet Riot 10 (also alternatively known as just 10, or Quiet Riot Number 10) is the twelfth studio album by the heavy metal band Quiet Riot, which was released
on June 27, 2014.

 It is their first studio album since 1988's "QR" not to feature longtime and founding vocalist Kevin DuBrow in any newly recorded material, due to his death in
November 2007.

 It is also the band's first album since reuniting in 2010.

 Although a studio album, the final four tracks on "Quiet Riot 10" are live performances taken from some of the band's final shows with DuBrow in 2007.

 Love/Hate vocalist Jizzy Pearl joined the band in November 2013 and performs lead vocals on the six studio tracks.
</item 7>

<item 8>
The Promised Land (Sagol 59 album)
A live show recording was released digitally in April 2017 as "The Promised Land at The Deanery, Brooklyn NY 3-23-2017".

 Live in Cafe Bialik, Tel Aviv, a soundboard concert recording, was released July 4th, 2017.
</item 8>

<item 9>
Kiss Me Quiet (song)
"Kiss Me Quiet" is a song recorded by Canadian country singer Jess Moskaluke for her second extended play of the same name (2015).

 It was written by Kelly Archer, Corey Crowder, and Emily Shackelton and was produced by Crowder.

 "Kiss Me Quiet" was released August 28, 2015 as the EP's lead single.

 The song was Moskaluke's first solo top 10 on the Canada Country chart.
</item 9>

<item 10>
List of songs recorded by Faith No More
Faith No More, a San Francisco-based band, have recorded approximately 100 songs over the course of their career; this includes material from six studio albums,
one live album, and numerous B-side tracks and out-takes.

 Faith No More were founded in 1981 as Sharp Young Men, and changed their name to Faith No Man before releasing the 1982 double A-side single "Quiet in Heaven"
/ "Song of Liberty".

 Upon assuming the name Faith No More, the band's first two full-length albums, "We Care a Lot" and "Introduce Yourself", were driven mostly by new vocalist
Chuck Mosley and the "metallic guitar" of Jim Martin, blending elements of rap and heavy metal music.

 Mosley was later replaced by Mr. Bungle vocalist Mike Patton, who added lyrics to the already-written music for 1989's "The Real Thing".

 Their next studio album, "Angel Dust", moved away from the band's rap-influenced sound to experiment with different musical genres; a trend which became much
more pronounced on the 1995 album "King for a Day... Fool for a Lifetime".
</item 10>

<item 11>
String Quartet No. 6 (Bartók)
Due to the difficulties of the war, communication between Bartók and Székely was difficult, and the quartet was not premiered until 20 January 1941, when the
Kolisch Quartet, to whom the work is dedicated, gave its premiere at the Town Hall in New York City.
</item 11>

<item 12>
Quiet in Heaven/Song of Liberty
"Quiet in Heaven"/"Song of Liberty" is a double A-side single, and is the only official release, by Faith No Man (stylised as Faith•No Man•), before the
majority of their members quit and formed Faith No More.

 The songs have not appeared in any of the band's compilation albums and have not been performed live since Mike Morris left the band.
</item 12>

<item 13>
Corcovado (song)
"Corcovado" (known in English as "Quiet Nights of Quiet Stars") is a bossa nova song written by Antônio Carlos Jobim in 1960.

 An English lyric was later written by Gene Lees.

 The Portuguese title refers to the Corcovado mountain in Rio de Janeiro.

 Andy Williams recorded the song with English lyrics, reaching #92 in the "Billboard" Hot 100 and #18 in the Hot Adult Contemporary Tracks chart in 1965.

 Also receiving air-play, contemporaneously with Andy Williams' recording of "Quiet Nights," was Kitty Kallen's version.

 Her album, titled "Quiet Nights," was released by 20th Century-Fox Records in 1964.
</item 13>

<item 14>
Jefferson's Tree of Liberty
On February 1, 2009, more tour dates and venues were announced by the band's manager Michael Gaiman, with additional plans to continue the tour through 2010 and
bring it to Australia and South America.

 David Grisman joined the band for the April 2009 tour dates.

 The band's promotion for the album ended in June 2009 as the band changed their set-list to Jefferson Airplane's Woodstock Festival material and started
touring with the "Heroes of Woodstock" through the end of October.
</item 14>

<item 15>
Clearview 77
The opening track on their 2000 EP "Another Story" produced by Agnostic Front frontman Roger Miret was played on K-ROCK's "The Buzz" with Matt Pinfield.

 This led to many 1st's for the band as they performed on live TV for "Studio Y" on cables Metro Channel.

 Clearview 77 also received ample airplay on national radio with their cover of the U2 classic "With or Without You" in 2002.

 At the tail end of their career the band recorded 2 songs and filmed TV commercial spots for the cable network TNN.

 The promo spots for the networks James Bond marathon aired on MTV, ESPN, TNN, TNT, TV Land, and Nickolodeon in the winter of 2002.

 The band parted ways and retired in the beginning of 2004.
</item 15>

<item 16>
Jefferson's Tree of Liberty
Jefferson's Tree of Liberty is the tenth album by Jefferson Starship, released on September 2, 2008.

 It is the band's first studio album since 1999's "Windows of Heaven".

 The new album includes cover songs from Irish, American, English, and Latin-American traditions.

 The title is a reference to Thomas Jefferson's quotation, "The tree of liberty must be refreshed from time to time with the blood of patriots and tyrants."

 The idea began in 2003 as "The Cuba Project", which was to include classic protest and folk songs recorded in Cuba.

 In 2008 the album was finally recorded but in California.

 About half of the songs planned for The Cuba Project were used on the final cut, with other songs coming from Jefferson Starship's previous repertoire and
another project band member Paul Kantner had planned called "On the Threshold of Fire."

 The promotional tour for the album began in late June with shows at Larkspur, California followed by tours in the US and Europe before the album's release, and
continued through December 2008 with a further tour in the US and a tour in Japan.
</item 16>

<item 17>
Into the Mirror Live
Into The Mirror Live / Black Reflections is live promotional EP of the band Sanctuary recorded on May 12, 1990 at The Country Club in Reseda, California, during
their "Into the Mirror Black" tour.

 Approximately 1000 CD copies of this were made and less than 500 were ever distributed to radio stations and record stores.

 Because of contractual problems with Epic Records, the full version was never released for public consumption.

 Epic Records destroyed 500+ copies of this CD.

 Warrel Dane has stated on several occasions that he has the master tapes and copyrights of the full show and intended to have it finally released.

 To date that has not happened.

 This CD has been heavily pirated over the years as a 2-on-1 CD with the Satan's Host "Metal From Hell" album on the notorious Reborn Classics record label.
</item 17>

<item 18>
The Promised Land (Sagol 59 album)
The Promised Land: The Grateful Dead / Jerry Garcia Hebrew Project is a 2015 album by Sagol 59 and Ami Yares, featuring Hebrew language covers of songs by The
Grateful Dead and Jerry Garcia.

 It was released on April 17, 2015.

 The album was followed, in August 2015, by "The Promised Land Acoustic Sessions" EP, which contained four additional recordings: Hebrew renditions of "Ripple",
"Brown Eyed Women", "Friend of The Devil" and "Ship Of Fools".

 "The Pita Tapes" followed in March 2016, containing two unreleased demo recordings of songs often covered by The Grateful Dead and Garcia (Merle Haggard's
"Mama Tried" and Johnny Russell's "Catfish John").

 A nine-track limited edition Vinyl LP was released on April 2016.

 On August 1, 2016, studio recordings of "Deep Elem Blues" and "Half-Step Mississippi Uptown Toodeloo" were released digitally, to coincide with Garcia's
birthday.
</item 18>

<item 19>
Come from the Heart
"Come from the Heart" is a country music song written by Richard Leigh and Susanna Clark and published in 1987.

 It is most known through the 1989 single by Kathy Mattea, released in conjunction with her album "Willow in the Wind", though the song was first recorded and
released on the 1987 Don Williams album "Traces" and also released in 1988 by Clark's husband on his album "Old Friends".
</item 19>

<item 20>
Faith No More
Faith No More (sometimes abbreviated as FNM) is an American rock band from San Francisco, California, formed in 1979.

 Before settling on their current name in 1982, the band performed under the names Sharp Young Men and later Faith No Man.

 Bassist Billy Gould and drummer Mike Bordin are the longest remaining members of the band, having been involved with Faith No More since its inception.

 The band underwent several lineup changes early in their career, along with some major changes later on.

 The current lineup of Faith No More consists of Gould, Bordin, keyboardist Roddy Bottum, guitarist Jon Hudson and vocalist Mike Patton.
</item 20>
=== END ITEM id=bd5ea314f5fe4d2b ===

=== ITEM id=a32c762ec8e5b192 ===
Gold sentences and facts:
Sentence 0: Mumbai ( Marathi : मुंबई ) , from Bombay , renamed in 1995
  Fact 0.0: Mumbai has the Marathi name मुंबई.
  Fact 0.1: Mumbai was previously named Bombay.
  Fact 0.2: Mumbai was renamed in 1995.

Retrieved items:
<item 1>
Economy of India
Civil aviation in India traces its beginnings to 18 February 1911 , with the first commercial flight from Allahabad to Naini . Henri Pequet , a French aviator ,
carried 6,500 pieces of mail on a Humber biplane . On 15 October 1932 , J.R.D. Tata flew a consignment of mail from Karachi to Juhu Airport . His airline later
became Air India . In March 1953 , the Indian Parliament passed the Air Corporations Act . India 's airline industry was nationalised and the eight domestic
airlines operating independently at that time , Deccan Airways , Airways India , Bharat Airways , Himalayan Aviation , Kalinga Airlines , Indian National
Airways , Air India and Air Services of India were merged into two government - owned entities . Indian Airlines focussed on domestic routes and Air India
International on international services . The International Airports Authority of India ( IAAI ) was constituted in 1972 while the National Airports Authority
was constituted in 1986 . The Bureau of Civil Aviation Security was established in 1987 following the crash of Air India Flight 182 .
</item 1>

<item 2>
Renaming of cities in India
It is an indigenizing toponymic '' Jump up ^ Reserve Bank of India 's instructions for banks & banking operations Reserve Bank of India 2001 Page 713 `` The new
name `` Mumbai '' should be reflected in both English and Hindi and the change in name is to be brought about in all official communications , name plates ,
sign boards , office seals , rubber stamps , etc . '' Jump up ^ Perveez Mody The Intimate State : Love - Marriage and the Law in Delhi Page 59 - 2008 ``
Throughout this book , I refer to India 's commercial capital as Bombay rather than Mumbai ... I am well aware of the name - change effected by an Act of the
Indian Parliament in 1997 that made the city officially ' Mumbai ' ... It is the same convention I adopt when referring to Calcutta rather than Kolkata . ''
Jump up ^ Pingali Sailaja Indian English Page 16 2009 `` Bombay is now called Mumbai , Madras is now Chennai and Calcutta is Kolkata , in an attempt to
de-anglicise them . In this work , the earlier names are retained since these names were used during the period that we mostly cover . ''
</item 2>

<item 3>
Renaming of cities in India
Other changes were only changes in some of the indigenous languages . For example , the renaming of the Madras Presidency to Madras State in 1947 and then Tamil
Nadu in 1969 required non-Tamil speakers to change from an approximation of the British name ( Tamil : மதராஸ் மாகாணம் Madras Presidency , then Madras State
Tamil : மதராஸ் மாநிலம் ) to a native Tamil name ( Tamil : தமிழ்நாடு Tamil Nadu , `` Tamil land '' ) . In general , changes to the local names of cities in the
indigenous languages are less common . However , a change in English may sometimes also be a reflection of changes in other Indian languages other than the
specific local one .
</item 3>

<item 4>
Renaming of cities in India
Renaming of cities in India - Wikipedia Renaming of cities in India Jump to : navigation , search The renaming of cities in India started in 1947 following the
end of the British imperial period . Several changes were politically controversial , and not all proposed changes were implemented . Each had to be approved by
the central government in New Delhi . The renaming of states and territories in India has also taken place , but until recently with actual substantial name
changes in both local language and in English such as the old British state name of Travancore - Cochin to Kerala ( 1956 ) . The most notable recent exceptions
are Indian English spelling - changes of Orissa to Odisha ( March 2011 ) and the Union Territory of Pondicherry ( which includes the City of Pondicherry ) to
Puducherry .
</item 4>

<item 5>
Renaming of cities in India
The name changes are not without controversy among Indians . In several instances , the name change represents a struggle between a cosmopolitan elite and a
local , regional - language populace over defining the city in ways that go far beyond a simple change of name . '' Jump up ^ Steven I. Wilkinson Votes and
Violence : Electoral Competition and Ethnic Riots in India 2006 Page 23 `` The BJP proposed in 1990 and 2001 that Ahmedabad be renamed `` Karnavati . '' Hindu ,
June 1 1 , 2001 . Similar proposals have been made to rename Allahabad `` Prayag . '' Jump up ^ Cosmopolitanism - Page 73 Carol A. Breckenridge , Sheldon
Pollock , Homi K. Bhabha - 2002 `` In one sense , the decision to officialise the name Mumbai is part of a widespread Indian pattern of replacing names
associated with colonial rule with names associated with local , national , and regional heroes .
</item 5>

<item 6>
Renaming of cities in India
Madhya Bharat → Madhya Pradesh ( 1 November 1959 ) Madras State → Tamil Nadu ( 14 January 1969 ) Mysore State → Karnataka ( 1 November 1973 ) Uttaranchal →
Uttarakhand ( 1 January 2007 ) Orissa → Odisha ( 4 November 2011 ) Cities ( edit ) Notable city names that were officially changed by legislation after
independence include : Jabalpur ( Hindi : जबलपुर ) , from Jubbulpore , respelled in 1947 Jajmau ( Hindi : जाजमऊ ) , from Jajesmow , respelled in 1948 Kanpur (
Hindi : कानपुर ) , from Cawnpore , respelled in 1948 Vadodara ( Gujarati : વડોદરા ) , from Baroda , respelled in 1974 Thiruvananthapuram ( Malayalam :
തിരുവനന്തപുരം ) , from Trivandrum ,
</item 6>

<item 7>
Renaming of cities in India
from Ootacamund and its short form Ooty Viluppuram , from Vizhupparaiyar And Vizhimaa Nagaram Varanasi , from Benares Vatakara , from Badagara Virudhachalam ,
from Vriddhachalam ancient name Thirumudhukundram Vijayawada , from Bejawada Visakhapatnam , from Waltair , and before that Vizagapatnam and its short form
Vizag Town names that derive from ancient names : Mandi , derived from Mandav Nagar Nellore , in ancient times Simhapuri Proposed changes ( edit ) Several other
changes have been proposed for states and towns . States and Union territories ( edit ) Goa to Govapuri Kerala to Keralam Nagaland to Naganchi West Bengal to
Bengal Towns ( edit ) Ahmedabad to Karnavati Allahabad to Prayagraj Aurangabad to Sambhajinagar Bhopal to Bhojpal Hyderabad to Bhagyanagar Mahabubabad to
Manukota Mahbubnagar to Palamuru Need for unification of spelling ( edit ) India has various local languages .
</item 7>

<item 8>
Renaming of cities in India
Slate.com . Retrieved 2012 - 08 - 15 . Jump up ^ ( 1 ) Jump up ^ Deccan Herald : Centre clears change in names of Karna cities , Belgaum now Belagavi Jump up ^
Times of India : Karnataka cities get new names Jump up ^ Temples and legends of Himachal Pradesh - Page 38 Pranab Chandra Roy Choudhury - 1981 `` Mandi takes
the name from Mandavya . The name of the place was first Mandav Nagar and then corrupted into Mandi . '' Jump up ^ Gazetteer of the Nellore District : Brought
Up to 1938 - Page 151 Government Of Madras Staff , Government of Madras - 1942 `` ... of the Ramayana ( 2000 -- 1500 BC ) was a dense jungle , while the town of
Nellore , which came into existence only several centuries later , was known as Simhapuri ( Lion 's town ) , from the supposed existence of lions in the
adjacent forests . '' Jump up ^ `` Goa to become Govapuri '' .
</item 8>

<item 9>
Renaming of cities in India
from Cannanore Kollam , from Quilon Koyilandy , from Quilandi Kozhikode , from Calicut Kumbakonam from ancient name Kudanthai Mayiladuthurai from Mayavaram
ancient name Mayuram Narmada , from Nerbudda Nagaon ( Assamese : নগাওঁ ) , from Nowgong Palakkad , from Palghat Panaji , from Panjim Pune , from Poona
Ramanathapuram , from Ramnad Sagar , from Saugor Shimla , from Simla Thalassery , from Tellicherry Thanjavur , from ancient name Tanjore Thoothukudi , from
Tuticorin Thrissur , from Trichur Tindivanam , from Tinthirivanam Tiruchirapalli , from Trichinopoly and its short form Trichy Tirunelveli , from Tinnevelly
Tiruvallikeni , from Triplicane Udhagamandalam , from Ootacamund and its short form Ooty Viluppuram ,
</item 9>

<item 10>
Renaming of cities in India
Many people argue that such confusion can lead to indeterminate and / or unintended consequences See also ( edit ) India portal List of renamed Indian cities
and states Renaming in South Africa References ( edit ) Jump up ^ India and the World Bank : The Politics of Aid and Influence - Page 126 Jason A. Kirk - 2011
`` Orissa ( Note : This state was officially renamed Odisha in March 2011 ) '' Jump up ^ The Hindu Nationalist Movement and Indian Politics , 1925 to the 1990s
. - Page 134 Christophe Jaffrelot 1999 - `` The new state included Madhya Bharat , the Bhopal region , the former Vindhya Pradesh , Mahakoshal and Chhattisgarh
( the last two regions forming the Hindi - speaking parts in the former Madhya Pradesh ; see map , pp. xxii - xxiii ) . '' Jump up ^ Mira Kamdar Planet India :
How the Fastest Growing Democracy Is Transforming ... 2007 Author 's introduction Page xi `` India 's information - technology capital 's new name , should it
be adopted , will mean `` town of boiled beans . ''
</item 10>

<item 11>
Renaming of cities in India
from Bangalore , respelled in 2007 Belagavi from Belgaum in 2014 Tumakuru from Tumkur in 2014 Hubballi from Hubli in 2014 Shivamogga from Shimoga in 2014
Hosapete from Hospet in 2014 Mysuru from Mysore in 2014 Kalaburagi from Gulbarga in 2014 Chikkamagaluru from Chikmagalur Vijapura from Bijapur in 2014 Ballari
from Bellary in 2014 Mangaluru from Mangalore in 2014 Rajahmahendravaram from Rajahmundry in 2015 Gurugram from Gurgaon in 2016 For others , by state order ,
see list of renamed Indian cities and states . Alappuzha , from Alleppey Guwahati ( Assamese : গুৱাহাটী ) , from Gauhati Indore , from Indhur Kanchipuram from
Kāñci - pura And Conjevaram Kannur , from Cannanore Kollam ,
</item 11>

<item 12>
Renaming of cities in India
In the early years after Indian independence , many name changes were effected in northern India for English spellings of Hindi place names that had simply been
romanised inconsistently by the British administration -- such as the British spelling `` Jubbulpore , '' renamed `` Jabalpur '' ( जबलपुर ) among the first
changes in 1947 . These changes did not generate significant controversy . More recent and high - profile changes -- including renaming such major cities as
Calcutta to Kolkata -- have generated greater controversy . Since independence , such changes have typically been enacted officially by legislation at local or
national Indian government level , and may or may not then be adopted by the Indian media , particularly the influential Indian press . In the case of smaller
towns and districts which were less notable outside and inside India , and where a well known English name ( or exonym ) could not be said to exist , older
spellings used under British India may not have had any specific legislation other than changes in practice on the romanisation of indigenous Indian language
names .
</item 12>

<item 13>
Renaming of cities in India
Realignment of the official Indian English name to an alternative local name ( edit ) Aside from changes to the official English spellings of local names there
have also been renaming proposals to realign the official name , hence the English name with an alternative local name . Ethnically sensitive examples include
the proposals by the Bharatiya Janata Party ( 1990 , 2001 ) to rename Ahmedabad to Karnavati and Allahabad to Prayag . These two proposals are changes from the
Muslim ( or Mughal ) name to a Hindu native name . These can be represented as a change from Urdu language to Hindi language , but since the two languages are
variants of Hindustani the proposal is effectively a cultural and ethno - religious proposal rather than a linguistic one . Adoption of name changes in India
and overseas ( edit ) Official name changes naturally take place quickly if not immediately in official government sources . Adoption may be slower among the
media in India and abroad , and among Indian authors . Important examples ( edit ) Main article : List of renamed places in India States ( edit ) Travancore -
Cochin → Kerala ( 1 November 1956 ) .
</item 13>

<item 14>
Renaming of cities in India
Jump up ^ Calcutta : A Cultural and Literary History - Page 3 Krishna Dutta - 2003 `` nationalist stance , like Bombay , which changed its name to Mumbai , or
Madras , which has become the unrecognisable Chennai , Calcutta has preferred a comparatively minor name change , which frankly is a bit of a multicultural
mishmash . '' Jump up ^ `` David Rumsey : Geographical Searching with MapRank Search ( beta ) '' . Rumsey.mapranksearch.com . Retrieved 2012 - 08 - 15 . Jump up
^ Beam , Christopher ( 2006 - 07 - 12 ) . `` How Bombay became Mumbai . - Slate Magazine '' . Slate.com . Retrieved 2012 - 08 - 15 .
</item 14>

<item 15>
Renaming of cities in India
from Trivandrum , respelled in 1991 Mumbai ( Marathi : मुंबई ) , from Bombay , renamed in 1995 Kochi ( Malayalam : കൊച്ചി ) , from Cochin , respelled in 1996
Chennai ( Tamil : சென்னை ) , from Madras , renamed in 1996 Kolkata ( Bengali : কলকাতা ) , from Calcutta , respelled in 2001 Kadapa ( Telugu : కడప ) , from
Cuddapah , respelled in 2005 Puducherry ( Tamil : புதுச்சேரி ) , from Pondicherry , renamed in 2006 Bengaluru ( Kannada : ಬೆಂಗಳೂರು ) , from Bangalore ,
</item 15>

<item 16>
Renaming of cities in India
Contents ( hide ) 1 Renaming in local languages 2 Renaming in English 2.1 Change in official English spelling 2.2 Realignment of the official Indian English
name to an alternative local name 2.3 Adoption of name changes in India and overseas 3 Important examples 3.1 States 3.2 Cities 4 Proposed changes 4.1 States
and Union territories 4.2 Towns 5 Need for unification of spelling 6 See also 7 References 8 External links Renaming in local languages ( edit ) In the
post-colonial era , several Indian states ' names were changed . Some of these changes coincided with the States Reorganisation Act of 1956 , a major reform of
the boundaries of India 's states and territories that organised them along linguistic lines . At this time , for example , Travancore - Cochin was renamed
Kerala .
</item 16>

<item 17>
Renaming of cities in India
For example , the change of Madras ( Tamil : மதராஸ் Madras ) to Chennai ( Tamil : சென்னை Chennai ) was reflected in many of India 's languages , and
incidentally in English , while the Tamil endonym had always been Chennai and remained unaffected by the change . Renaming in English ( edit ) Change in
official English spelling ( edit ) The renaming of cities is often specifically from English to Indian English in connection with that dialect 's internal
reforms . In other words , the city itself is not actually renamed in the local language , and the local name ( or endonym ) in the indigenous languages of
India does not change , but the official spelling in Indian English is amended . An example is the change from English `` Calcutta '' to English `` Kolkata ''
-- the local Bengali name ( কলকাতা Kôlkata ) did not change . Such changes in English spelling may be in order to better reflect a more accurate phonetic
transliteration of the local name , or may be for other reasons .
</item 17>

<item 18>
Renaming of cities in India
At this time , for example , Travancore - Cochin was renamed Kerala . Later state name changes include the reorganisation of Madhya Bharat into Madhya Pradesh
in 1959 ; and the renamings of the Madras State to Tamil Nadu in 1969 , of the Mysore State to Karnataka in 1973 , and of Uttaranchal to Uttarakhand in 2007 .
Name changes have varied with respect to the levels of language at which they have been applied , and also accepted . Some of these local name changes were
changes made in all languages : the immediate local name , and also all India 's other languages . An example of this is the renaming of predominantly Hindi -
speaking Uttaranchal ( Hindi : उत्तराञ्चल ) to a new local Hindi name ( Hindi : उत्तराखण्ड Uttarakhand ) . Other changes were only changes in some of the
indigenous languages .
</item 18>

<item 19>
Renaming of cities in India
Jump up ^ `` Goa to become Govapuri '' . Jump up ^ `` Nagaland to be renamed '' . Aaj Tak . Jump up ^
http://www.dailypioneer.com/state-editions/lucknow/allahabad-all-set-to-get-new-name.html Jump up ^ TNN , Dec 18 , 2006 , 02.42 am IST ( 2006 - 12 - 18 ) . ``
Now , Indore to become Indur , Bhopal Bhojpal - The Times of India '' . The Times of India . Retrieved 2010 - 11 - 04 . CS1 maint : Multiple names : authors
list ( link ) Jump up ^ http://www.igovernment.in/opinion/41631/merging-npr-uid?source=igov External links ( edit ) Renaming roads : A ' meaningless ' exercise
12 Cities in Karnataka get a name change India 's Bangalore in name change Shashi Tharror : Becoming Bengaloorued Retrieved from ``
https://en.wikipedia.org/w/index.
</item 19>

<item 20>
Economy of India
This was a decline from the earlier Mughal era , when 85 % of the population resided in villages and 15 % in urban centers under Akbar 's reign in 1600 .
Urbanisation generally remained sluggish in British India until the 1920s , due to the lack of industrialisation and absence of adequate transportation .
Subsequently , the policy of discriminating protection ( where certain important industries were given financial protection by the state ) , coupled with the
Second World War , saw the development and dispersal of industries , encouraging rural -- urban migration , and in particular the large port cities of Bombay ,
Calcutta and Madras grew rapidly . Despite this , only one - sixth of India 's population lived in cities by 1951 . The impact of British rule on India 's
economy is a controversial topic . Leaders of the Indian independence movement and economic historians have blamed colonial rule for the dismal state of India
's economy in its aftermath and argued that financial strength required for industrial development in Britain was derived from the wealth taken from India .
</item 20>
=== END ITEM id=a32c762ec8e5b192 ===

=== ITEM id=69a683042fc49a51 ===
Gold sentences and facts:
Sentence 0: Heavenly Creatures is a 1994 New Zealand psychological drama directed by Peter Jackson, from a screenplay he co-wrote with his partner, Fran Walsh, about the notorious 1954 Parker–Hulme murder case in Christchurch, New Zealand.
  Fact 0.0: Heavenly Creatures is a 1994 New Zealand psychological drama.
  Fact 0.1: Heavenly Creatures was directed by Peter Jackson.
  Fact 0.2: Peter Jackson co-wrote the screenplay with his partner, Fran Walsh.
  Fact 0.3: Heavenly Creatures is about the notorious 1954 Parker-Hulme murder case.
  Fact 0.4: The Parker-Hulme murder case took place in Christchurch, New Zealand.
Sentence 1:  The main premise deals with the relationship between two teenage girls, Pauline Parker and Juliet Hulme, who murder Parker's mother.
  Fact 1.0: The main premise of Heavenly Creatures deals with the relationship between two teenage girls, Pauline Parker and Juliet Hulme.
  Fact 1.1: Pauline Parker and Juliet Hulme murder Pauline Parker's mother.
Sentence 2: Anne Perry (born 28 October 1938 as Juliet Marion Hulme) is an English author of historical detective fiction, best known for her Thomas Pitt and William Monk series.
  Fact 2.0: Anne Perry was born on 28 October 1938 as Juliet Marion Hulme.
  Fact 2.1: Anne Perry is an English author of historical detective fiction.
  Fact 2.2: Anne Perry is best known for her Thomas Pitt and William Monk series.

Retrieved items:
<item 1>
Hulder
A hulder is a seductive forest creature found in Scandinavian folklore.

 (Her name derives from a root meaning "covered" or "secret".)

 In Norwegian folklore, she is known as huldra ("the [archetypal] hulder", though folklore presupposes that there is an entire Hulder race and not just a single
individual).

 She is known as the skogsrå "forest spirit" or Tallemaja "pine tree Mary" in Swedish folklore, and ulda in Sámi folklore.

 Her name suggests that she is originally the same being as the völva divine figure Huld and the German Holda.
</item 1>

<item 2>
Heavenly Creatures
Heavenly Creatures is a 1994 New Zealand psychological drama directed by Peter Jackson, from a screenplay he co-wrote with his partner, Fran Walsh, about the
notorious 1954 Parker–Hulme murder case in Christchurch, New Zealand.

 The film features Melanie Lynskey and Kate Winslet in their screen debuts with supporting roles by Sarah Peirse, Diana Kent, Clive Merrison, and Simon
O'Connor.

 The main premise deals with the relationship between two teenage girls, Pauline Parker and Juliet Hulme, who murder Parker's mother.

 The events of the film cover the period from their meeting in 1952 to the murder in 1954.
</item 2>

<item 3>
Kathryn Drysdale (born December 1981) is an English actress known for Louise Brooks in *Two Pints of Lager and a Packet of Crisps* (2001–09), roles in *Vanity
Fair*, *Benidorm*, *Any Human Heart*, *Tripping Over*, and *Doctor Who*, and Meghan Markle in *The Windsors*. *These Old Broads* is a 2001 Carrie Fisher
television film starring Debbie Reynolds, Shirley MacL
</item 3>

<item 4>
Keri Hulme
Keri Hulme (born 9 March 1947) is a New Zealand writer.

 Her only novel, "The Bone People", won the Booker Prize in 1985.
</item 4>

<item 5>
Julia (1977 film)
Julia is a 1977 American drama film directed by Fred Zinnemann, from a screenplay by Alvin Sargent.

 It is based on a chapter from Lillian Hellman's book "Pentimento" about the author's relationship with a lifelong friend, "Julia," who fought against the Nazis
in the years prior to World War II.

 Hellman said the story was true, but critics have challenged its accuracy.

 The film in DeLuxe Color was produced by Richard Roth, with Julien Derode as executive producer and Tom Pevsner as associate producer.
</item 5>

<item 6>
Kate Winslet, a British actress and singer, debuted as Juliet Hulme in *Heavenly Creatures* (1994). Her early films included *Sense and Sensibility* (1995),
earning a Best Supporting Actress Oscar nomination; *Jude* and *Hamlet* (1996); and *Titanic* (1997), which brought Best Actress nominations from the Academy,
Golden Globe, and Screen Actors Guild Awards.
</item 6>

<item 7>
Juno Temple
Juno Temple (born 21 July 1989) is an English actress.

 She has appeared in films such as " Black Mass", "The Other Boleyn Girl", "Wild Child", "Atonement", "Maleficent", "The Three Musketeers" and "The Dark Knight
Rises".

 She also had a starring role in the HBO period drama series "Vinyl".
</item 7>

<item 8>
Peter Elliott (actor)
Peter Elliott is a leading New Zealand actor.

 He has appeared in numerous television shows including "Shortland Street", "Gloss" and .

 He has also appeared in several movies including "Heavenly Creatures".

 Peter has a daughter Lucy Elliott who is an actress, playing character Dayna Jenkins on "Shortland Street" in 2013.
</item 8>

<item 9>
Kathryn Drysdale
Kathryn Drysdale (born December 1981) is an English actress known for her role as Grace Shelley in The West End show "The Ruling Class" opposite James Mcavoy,
as Taylor in the movie "St Trinian's", Rhoda Swartz in Mira Nair's Vanity Fair, and Louise Brooks in the BBC comedy series "Two Pints of Lager and a Packet of
Crisps" from 2001 until her departure from the show in 2009.

 She has also starred in the fourth series of the ITV sitcom "Benidorm" and as Brownwell in William Boyd's award-winning "Any Human Heart" opposite Jim
Broadbent.

 She previously worked with Broadbent on Mira Nair's feature adaptation of William Thackery's "Vanity Fair" starring Reese Witherspoon.

 She played the role of mixed-race heiress Rhoda Swartz.

 She is also known for her role as Lizzie in the drama series "Tripping Over" by Mike Bullen.

 She appeared in "Doctor Who" as Bliss in the episode "Love & Monsters".

 She currently plays Meghan Markle in season 2 of "The Windsors".
</item 9>

<item 10>
Kate Winslet filmography
Kate Winslet is a British actress and singer who has appeared in numerous films and television series.

 Her film debut was as Juliet Hulme in the 1994 film "Heavenly Creatures".

 She went on to appear in the later 1990s films "Sense and Sensibility" as Marianne Dashwood (1995), which earned her a nomination for the Academy Award for
Best Supporting Actress, "Jude" as Sue Bridehead (1996), "Hamlet" as Ophelia (1996) and "Titanic" as Rose DeWitt Bukater (1997).

 For her role in "Titanic", it earned her Best Actress nominations for an Academy Award, Golden Globe and Screen Actors Guild Award.
</item 10>

<item 11>
Chloe (film)
Chloe is a 2009 erotic thriller film directed by Atom Egoyan, a remake of the 2003 French film "Nathalie...".

 It stars Julianne Moore, Liam Neeson, and Amanda Seyfried in the title role.

 Its screenplay was written by Erin Cressida Wilson, based on the earlier French film, written by Anne Fontaine.
</item 11>

<item 12>
The entries survey theatre, film and literary figures/works: Boucicault’s 1860 Irish melodrama *The Colleen Bawn*; director Jules Wright and actress-filmmaker
Laura Bayley; films including *Summer Holiday*, *Trio*, *Julia*, *The King and I*, and *Anna and the King of Siam*; and plays by Lillian Hellman, Steven Dietz,
Aphra Behn, John Burgoyne, and Thornton
</item 12>

<item 13>
The Bone People
The Bone People (styled by the writer and in some editions as the bone people) is a Booker Prize-winning 1984 novel by New Zealand writer Keri Hulme.
</item 13>

<item 14>
Juliet Weber
Juliet Weber is a producer, director, writer, and an editor for the film industry.

 She co-produced films such as Fastpitch (2000) and Unchained Memories (2003).
</item 14>

<item 15>
Juno Temple (born 21 July 1989) is an English actress known for films including *Black Mass*, *The Other Boleyn Girl*, *Wild Child*, *Atonement*, *Maleficent*,
*The Three Musketeers* and *The Dark Knight Rises*. She starred in HBO’s period drama *Vinyl*.
</item 15>

<item 16>
Anne Perry
Anne Perry (born 28 October 1938 as Juliet Marion Hulme) is an English author of historical detective fiction, best known for her Thomas Pitt and William Monk
series.

 At the age of fifteen she was convicted of participating in the murder of her friend's mother, in 1954.

 She changed her name after serving her five-year sentence.
</item 16>

<item 17>
Parker–Hulme murder case
The Parker–Hulme murder case began in the city of Christchurch, New Zealand, on 22 June 1954, when Honora Rieper (also known as Honora Parker, her legal name)
was killed by her teenaged daughter, Pauline Parker, and Pauline's close friend Juliet Hulme (later known as Anne Perry).

 Parker was 16 at the time, while Hulme was 15.
</item 17>

<item 18>
The entries profile performers and productions, including *Doctor Who*, *EastEnders* and *Waterloo Road*. Juliet Weber is a producer, director, writer and
editor. Juno Temple starred in *Vinyl*; Holly Hunter won major awards for *The Piano*. Kathryn Drysdale played Louise Brooks and Meghan Markle. Kate Winslet
rose to prominence with *Heavenly Creatures* and *Titanic*. Cate Blanchett won two Oscars, including for *The Aviator*. Reese
</item 18>

<item 19>
Cate Blanchett (born 14 May 1969) is an acclaimed Australian actress and theatre director who has won two Academy Awards, three Golden Globes, three BAFTAs, six
AACTA Awards and three Screen Actors Guild Awards. She rose to international prominence as Elizabeth I in *Elizabeth* (1998), won a supporting-actress Oscar for
portraying Katharine Hepburn in *The Aviator* (2004), and earned a best-actress Oscar for *Blue
</item 19>

<item 20>
Cate Blanchett
Catherine Elise Blanchett, {'1': ", '2': ", '3': ", '4': "} ( ; born 14 May 1969) is an Australian actress and theatre director.

 She has received international acclaim and many accolades, including two Academy Awards, three Golden Globe Awards, three BAFTA Awards, six AACTA Awards, and
three Screen Actors Guild Awards. Blanchett came to international attention for her role as Elizabeth I of England in Shekhar Kapur's 1998 film "Elizabeth", for
which she won the BAFTA Award for Best Actress, the Golden Globe Award, and earned her first Academy Award for Best Actress nomination.

 Her portrayal of Katharine Hepburn in Martin Scorsese's 2004 film "The Aviator" brought her critical acclaim and many accolades, including the Academy Award
for Best Actress in a Supporting Role, making her the only actor to win an Oscar for portraying another Oscar-winning actor.

 In 2013, she starred as Jasmine Francis in Woody Allen's "Blue Jasmine", for which she won numerous accolades including the Academy Award for Best Actress.
</item 20>
=== END ITEM id=69a683042fc49a51 ===

=== ITEM id=20eb3c8226e080d0 ===
Gold sentences and facts:
Sentence 0: No . overall No. in season Title Directed by Written by Original air date U.S. viewers ( millions ) `` Pilot '' Adam Davidson Robert Kirkman & Dave Erickson August 23 , 2015 ( 2015 - 08 - 23 ) 10.13 Nick awakens in a heroin den in an abandoned church , to find his girlfriend Gloria eating a corpse . While fleeing , he is hit by a car and hospitalized . The doctor tells Madison and Travis that Nick 's claims about the incident are heroin hallucinations , but Travis believes Nick after visiting the church himself . Alicia becomes more worried about Nick 's chemical dependency . The next day , school closes early due to the high levels of absenteeism and rumors of an epidemic . Nick escapes from the hospital and meets with Calvin , hoping to learn if the drugs Calvin sold him caused him to hallucinate in the church . Calvin tries to kill Nick to prevent him from exposing Calvin as a drug dealer or impugning the quality of his drugs . In the ensuing struggle , Calvin is mortally shot . After Travis and Madison arrive , the zombified Calvin attacks them . Nick runs over Calvin repeatedly with Travis ' truck , and the three watch in disbelief as the mutilated Calvin is still able to turn his head towards them . `` So Close , Yet So Far '' Adam Davidson Marco Ramirez August 30 , 2015 ( 2015 - 08 - 30 ) 8.18 After the run - in with zombified Calvin , Nick , Madison , and Travis choose to flee to the desert , and they want Alicia , Liza , and Chris to follow . Alicia finds Matt ill in his disheveled house . Travis arrives and sees a bite on Matt , who convinces Alicia to leave . The group returns to Madison 's home to gather supplies . Nick suffers from heroin withdrawal , so Madison drives to her school to get him Oxycodone . There , she encounters Tobias scavenging food . A zombified Artie tries to bite Tobias , so Madison kills Artie and drives Tobias home . Chris ' bus is trapped in a traffic jam caused by a zombie shooting by the police . He films the event and joins in a protest against that and other recent fatal police shootings , when Travis and Liza meet up with him . A riot erupts after police shoot down another zombie , but the three Manawas find refuge with the Salazars in their gated barbershop - home . Travis tells Madison to take the kids to the desert without him ; he will catch up . Alicia witnesses her zombified neighbor , Mr. Dawson , attacking Mrs. Cruz across the street , but Madison prevents her from intervening . The group inside the barbershop remains trapped , while the riot outside intensifies . `` The Dog '' Adam Davidson Jack LoGiudice September 13 , 2015 ( 2015 - 09 - 13 ) 7.19 While a riot rages outside , a mob sets fire to the store adjoining the barbershop , forcing the Salazars and Manawas to flee . The group reaches Travis ' truck and escapes , but not before Griselda is injured by a collapsing scaffold . Unable to reach a hospital , the group drives to Madison 's house , where Nick , Madison , and Alicia temporarily flee when the zombified Mr. Dawson attempts to enter , attracted by the barking dog Nick had let in . Nick leads Madison and Alicia to the Trans ' house next door , where they take a shotgun . Travis arrives and is attacked by Mr. Dawson , who is shot and killed by Daniel . All three families decide to stay the night and evacuate in the morning . Nurse Liza tends to Griselda 's injured foot but notes that Griselda will die if not treated by a doctor . Ofelia tells Daniel they should flee with Travis , but Daniel insists his family can survive alone and will join his cousin later . The next morning , as the Clarks and Manawas start driving away , the National Guard arrives and quarantines the block . While Travis says , `` It 's going to get better , '' Daniel laments that it 's , `` too late , '' as he watches a guardsman mark the neighboring house . `` Not Fade Away '' Kari Skogland Meaghan Oppenheimer September 20 , 2015 ( 2015 - 09 - 20 ) 6.62 Days after the National Guard quarantines the neighborhood into a Safe Zone , residents try to live normally . Tensions build under the military rule . Madison is stressed by extra work caused by her home 's being overcrowded and Travis ' new role as civilian liaison . Chris shows a video to Travis and Madison of a light signaling from the Dead Zone . Travis talks Doug into getting mental help . Liza medically helps neighbors . Nick steals morphine from Hector via IV drip . Ofelia kisses Adams , who was unable to get Griselda 's medicine . Madison exchanges signals with the flashing light in the Dead Zone . She sneaks outside the fence to investigate and finds evidence that the guardsmen killed civilians , even the uninfected . Travis learns that Doug has been hospitalized for his mental issues . Dr. Exner determines that Liza is not technically a nurse . Daniel warns Madison of his El Salvador experience , when the sick were taken under the guise of receiving hospitalization but instead killed . Soldiers take Griselda and Nick to a hospital , but Nick 's family protests his departure . Liza agrees to go to assist the medical team , despite not wanting to leave her son . Travis retreats to the roof and sees the signal from the Dead Zone . Seconds later , he sees and hears gunfire , followed by darkness . 5 5 `` Cobalt '' Kari Skogland David Wiener September 27 , 2015 ( 2015 - 09 - 27 ) 6.66 In a military cell , Strand bribes a guardsman to save feverish Nick from being moved . Liza helps Dr. Exner with patients at the hospital . Chris is devastated that Liza left voluntarily to help at the hospital , but Travis promises to bring her back . Madison discovers Daniel detaining Adams in the Trans ' basement . Alicia and Chris get drunk in and vandalize the abandoned home of a wealthy family . Strand recruits Nick for an escape plot . Travis convinces Moyers ' squad to take him to the hospital to check on his friends . While en route , Moyers encourages Travis to shoot a zombie , but Travis is emotionally unable to pull the trigger . The soldiers stop to assist another squad in a building infested by zombies , and most of those soldiers , including Moyers , are overcome . The few survivors flee and drop off Travis near the Safe Zone . Travis learns that Daniel tortured Adams into revealing what `` Cobalt '' means : in the morning , all civilians will be killed , and the guardsmen will evacuate the city . Griselda dies of septic shock at the hospital ; Liza shoots her brain to prevent reanimation . Daniel visits a nearby sports arena to verify Adams ' story that it was sealed with 2,000 now - zombified civilians inside . 6 6 `` The Good Man '' Stefan Schwartz Robert Kirkman & Dave Erickson October 4 , 2015 ( 2015 - 10 - 04 ) 6.86 The group drives to the National Guard 's headquarters to rescue Liza , Griselda , and Nick . Adams agrees to be their guide when let go by Travis . The group infiltrates the base after Daniel distracts the guards by leading a horde of walkers from the arena . Travis , Madison , Daniel , and Ofelia go inside , while Alicia and Chris stay behind . Meanwhile , the walkers breach the perimeter defenses and swarm the base . Travis ' group reach the holding cells and set the detainees free before reuniting with Nick , Liza , and Strand . They try to escape through the medical ward , where they discover Dr. Exner has euthanized all of the patients . Dr. Exner tells them of an escape route before presumably committing suicide . Before they can escape , the group encounters Adams , who shoots Ofelia in the arm . Enraged , Travis brutally beats Adams and leaves him for dead . Strand leads the group to his oceanside mansion , where he reveals to Nick that he owns a yacht which he plans to escape on , called the Abigail . On the beach , Liza reveals to Madison that she had been bitten during the escape . Liza pleads with Madison and Travis to euthanize her before she turns . Travis promises to protect Chris before shooting Liza .
  Fact 0.0: The table lists each episode's overall number, season number, title, director, writer, original air date, and U.S. viewers in millions.
  Fact 0.1: Episode 'Pilot' was directed by Adam Davidson and written by Robert Kirkman and Dave Erickson.
  Fact 0.2: Episode 'Pilot' originally aired on August 23, 2015.
  Fact 0.3: Episode 'Pilot' had 10.13 million U.S. viewers.
  Fact 0.4: Nick awakens in a heroin den in an abandoned church, to find his girlfriend Gloria eating a corpse.
  Fact 0.5: While fleeing, Nick is hit by a car and hospitalized.
  Fact 0.6: The doctor tells Madison and Travis that Nick's claims about the incident are heroin hallucinations.
  Fact 0.7: Travis believes Nick after Travis visits the church himself.
  Fact 0.8: Alicia becomes more worried about Nick's chemical dependency.
  Fact 0.9: The next day, school closes early due to high levels of absenteeism and rumors of an epidemic.
  Fact 0.10: Nick escapes from the hospital and meets with Calvin, hoping to learn if the drugs Calvin sold him caused him to hallucinate in the church.
  Fact 0.11: Calvin tries to kill Nick to prevent him from exposing Calvin as a drug dealer or impugning the quality of his drugs.
  Fact 0.12: In the ensuing struggle, Calvin is mortally shot.
  Fact 0.13: After Travis and Madison arrive, the zombified Calvin attacks them.
  Fact 0.14: Nick runs over Calvin repeatedly with Travis's truck.
  Fact 0.15: The three watch in disbelief as the mutilated Calvin is still able to turn his head towards them.
  Fact 0.16: Episode 'So Close, Yet So Far' was directed by Adam Davidson and written by Marco Ramirez.
  Fact 0.17: Episode 'So Close, Yet So Far' originally aired on August 30, 2015.
  Fact 0.18: Episode 'So Close, Yet So Far' had 8.18 million U.S. viewers.
  Fact 0.19: After the run-in with zombified Calvin, Nick, Madison, and Travis choose to flee to the desert.
  Fact 0.20: Nick, Madison, and Travis want Alicia, Liza, and Chris to follow them to the desert.
  Fact 0.21: Alicia finds Matt ill in his disheveled house.
  Fact 0.22: Travis arrives and sees a bite on Matt.
  Fact 0.23: Matt convinces Alicia to leave.
  Fact 0.24: The group returns to Madison's home to gather supplies.
  Fact 0.25: Nick suffers from heroin withdrawal, so Madison drives to her school to get him Oxycodone.
  Fact 0.26: At the school, Madison encounters Tobias scavenging food.
  Fact 0.27: A zombified Artie tries to bite Tobias, so Madison kills Artie and drives Tobias home.
  Fact 0.28: Chris's bus is trapped in a traffic jam caused by a zombie shooting by the police.
  Fact 0.29: Chris films the event and joins in a protest against that and other recent fatal police shootings, when Travis and Liza meet up with him.
  Fact 0.30: A riot erupts after police shoot down another zombie.
  Fact 0.31: The three Manawas find refuge with the Salazars in their gated barbershop-home.
  Fact 0.32: Travis tells Madison to take the kids to the desert without him, and he will catch up.
  Fact 0.33: Alicia witnesses her zombified neighbor, Mr. Dawson, attacking Mrs. Cruz across the street.
  Fact 0.34: Madison prevents Alicia from intervening.
  Fact 0.35: The group inside the barbershop remains trapped, while the riot outside intensifies.
  Fact 0.36: Episode 'The Dog' was directed by Adam Davidson and written by Jack LoGiudice.
  Fact 0.37: Episode 'The Dog' originally aired on September 13, 2015.
  Fact 0.38: Episode 'The Dog' had 7.19 million U.S. viewers.
  Fact 0.39: While a riot rages outside, a mob sets fire to the store adjoining the barbershop, forcing the Salazars and Manawas to flee.
  Fact 0.40: The group reaches Travis's truck and escapes, but not before Griselda is injured by a collapsing scaffold.
  Fact 0.41: Unable to reach a hospital, the group drives to Madison's house.
  Fact 0.42: Nick, Madison, and Alicia temporarily flee when the zombified Mr. Dawson attempts to enter.
  Fact 0.43: Mr. Dawson is attracted by the barking dog Nick had let in.
  Fact 0.44: Nick leads Madison and Alicia to the Trans' house next door, where they take a shotgun.
  Fact 0.45: Travis arrives and is attacked by Mr. Dawson.
  Fact 0.46: Mr. Dawson is shot and killed by Daniel.
  Fact 0.47: All three families decide to stay the night and evacuate in the morning.
  Fact 0.48: Nurse Liza tends to Griselda's injured foot but notes that Griselda will die if not treated by a doctor.
  Fact 0.49: Ofelia tells Daniel they should flee with Travis.
  Fact 0.50: Daniel insists his family can survive alone and will join his cousin later.
  Fact 0.51: The next morning, as the Clarks and Manawas start driving away, the National Guard arrives and quarantines the block.
  Fact 0.52: Travis says 'It's going to get better.'
  Fact 0.53: Daniel laments that it's 'too late' as he watches a guardsman mark the neighboring house.
  Fact 0.54: Episode 'Not Fade Away' was directed by Kari Skogland and written by Meaghan Oppenheimer.
  Fact 0.55: Episode 'Not Fade Away' originally aired on September 20, 2015.
  Fact 0.56: Episode 'Not Fade Away' had 6.62 million U.S. viewers.
  Fact 0.57: Days after the National Guard quarantines the neighborhood into a Safe Zone, residents try to live normally.
  Fact 0.58: Tensions build under the military rule.
  Fact 0.59: Madison is stressed by extra work caused by her home's being overcrowded.
  Fact 0.60: Madison is stressed by Travis's new role as civilian liaison.
  Fact 0.61: Chris shows a video to Travis and Madison of a light signaling from the Dead Zone.
  Fact 0.62: Travis talks Doug into getting mental help.
  Fact 0.63: Liza medically helps neighbors.
  Fact 0.64: Nick steals morphine from Hector via IV drip.
  Fact 0.65: Ofelia kisses Adams, who was unable to get Griselda's medicine.
  Fact 0.66: Madison exchanges signals with the flashing light in the Dead Zone.
  Fact 0.67: Madison sneaks outside the fence to investigate.
  Fact 0.68: Madison finds evidence that the guardsmen killed civilians, even the uninfected.
  Fact 0.69: Travis learns that Doug has been hospitalized for his mental issues.
  Fact 0.70: Dr. Exner determines that Liza is not technically a nurse.
  Fact 0.71: Daniel warns Madison of his El Salvador experience, when the sick were taken under the guise of receiving hospitalization but instead killed.
  Fact 0.72: Soldiers take Griselda and Nick to a hospital, but Nick's family protests his departure.
  Fact 0.73: Liza agrees to go to assist the medical team, despite not wanting to leave her son.
  Fact 0.74: Travis retreats to the roof and sees the signal from the Dead Zone.
  Fact 0.75: Seconds later, Travis sees and hears gunfire, followed by darkness.
  Fact 0.76: Episode 'Cobalt' is overall number 5 and season number 5.
  Fact 0.77: Episode 'Cobalt' was directed by Kari Skogland and written by David Wiener.
  Fact 0.78: Episode 'Cobalt' originally aired on September 27, 2015.
  Fact 0.79: Episode 'Cobalt' had 6.66 million U.S. viewers.
  Fact 0.80: In a military cell, Strand bribes a guardsman to save feverish Nick from being moved.
  Fact 0.81: Liza helps Dr. Exner with patients at the hospital.
  Fact 0.82: Chris is devastated that Liza left voluntarily to help at the hospital.
  Fact 0.83: Travis promises to bring Liza back.
  Fact 0.84: Madison discovers Daniel detaining Adams in the Trans' basement.
  Fact 0.85: Alicia and Chris get drunk in and vandalize the abandoned home of a wealthy family.
  Fact 0.86: Strand recruits Nick for an escape plot.
  Fact 0.87: Travis convinces Moyers' squad to take him to the hospital to check on his friends.
  Fact 0.88: While en route, Moyers encourages Travis to shoot a zombie.
  Fact 0.89: Travis is emotionally unable to pull the trigger.
  Fact 0.90: The soldiers stop to assist another squad in a building infested by zombies.
  Fact 0.91: Most of those soldiers, including Moyers, are overcome.
  Fact 0.92: The few survivors flee and drop off Travis near the Safe Zone.
  Fact 0.93: Travis learns that Daniel tortured Adams into revealing what 'Cobalt' means.
  Fact 0.94: 'Cobalt' means that in the morning, all civilians will be killed, and the guardsmen will evacuate the city.
  Fact 0.95: Griselda dies of septic shock at the hospital.
  Fact 0.96: Liza shoots Griselda's brain to prevent reanimation.
  Fact 0.97: Daniel visits a nearby sports arena to verify Adams' story that it was sealed with 2,000 now-zombified civilians inside.
  Fact 0.98: Episode 'The Good Man' is overall number 6 and season number 6.
  Fact 0.99: Episode 'The Good Man' was directed by Stefan Schwartz and written by Robert Kirkman and Dave Erickson.
  Fact 0.100: Episode 'The Good Man' originally aired on October 4, 2015.
  Fact 0.101: Episode 'The Good Man' had 6.86 million U.S. viewers.
  Fact 0.102: The group drives to the National Guard's headquarters to rescue Liza, Griselda, and Nick.
  Fact 0.103: Adams agrees to be their guide when let go by Travis.
  Fact 0.104: The group infiltrates the base after Daniel distracts the guards by leading a horde of walkers from the arena.
  Fact 0.105: Travis, Madison, Daniel, and Ofelia go inside, while Alicia and Chris stay behind.
  Fact 0.106: Meanwhile, the walkers breach the perimeter defenses and swarm the base.
  Fact 0.107: Travis's group reaches the holding cells and sets the detainees free.
  Fact 0.108: Travis's group reunites with Nick, Liza, and Strand before trying to escape.
  Fact 0.109: The group tries to escape through the medical ward.
  Fact 0.110: The group discovers Dr. Exner has euthanized all of the patients in the medical ward.
  Fact 0.111: Dr. Exner tells them of an escape route before presumably committing suicide.
  Fact 0.112: Before they can escape, the group encounters Adams, who shoots Ofelia in the arm.
  Fact 0.113: Enraged, Travis brutally beats Adams and leaves him for dead.
  Fact 0.114: Strand leads the group to his oceanside mansion.
  Fact 0.115: At the mansion, Strand reveals to Nick that he owns a yacht which he plans to escape on, called the Abigail.
  Fact 0.116: On the beach, Liza reveals to Madison that she had been bitten during the escape.
  Fact 0.117: Liza pleads with Madison and Travis to euthanize her before she turns.
  Fact 0.118: Travis promises to protect Chris before shooting Liza.

Retrieved items:
<item 1>
Fear the Walking Dead (season 1)
On March 9 , 2015 , AMC announced it had ordered Fear the Walking Dead to series , with a two - season commitment . The second season , comprising 15 episodes ,
premiered on April 10 , 2016 . The season follows a dysfunctional , blended family composed of high school guidance counselor Madison Clark , her English
teacher fiancé Travis Manawa , her daughter Alicia , her drug - addicted son Nick , Travis ' son from a previous marriage , Chris , Chris ' mother Liza Ortiz ,
and others who join their group at the onset of the zombie apocalypse . Contents ( hide ) 1 Cast 1.1 Main cast 1.2 Supporting cast 2 Episodes 3 Production 3.1
Development 3.2 Casting 3.3 Filming 4 Reception 4.1 Critical response 4.2 Ratings 5 Home media releases 6 References 7 External links Cast ( edit ) Main cast (
edit ) Kim Dickens as Madison Clark : A high school guidance counselor , Travis ' girlfriend , Alicia and Nick 's mother , and Chris ' stepmother .
</item 1>

<item 2>
Fear the Walking Dead (season 1)
Rotten Tomatoes . Retrieved August 25 , 2015 . Jump up ^ `` Fear the Walking Dead : Season 1 '' . Metacritic . Retrieved August 25 , 2015 . Jump up ^
Vincentelli , Elisabeth ( August 20 , 2015 ) . `` ' Walking Dead ' prequel is creepily suspenseful '' . New York Post . Retrieved August 20 , 2015 . Jump up ^
Tucker , Ken ( August 5 , 2015 ) . `` ' Fear the Walking Dead ' : Artful Suspense , Not Bloody Horror '' . Yahoo TV . Retrieved August 20 , 2015 . Jump up ^
Goodman , Tim ( August 4 , 2015 ) . `` ' Fear the Walking Dead ' : TV Review '' . The Hollywood Reporter . Retrieved August 20 , 2015 . Jump up ^ Fienberg ,
Daniel ( August 20 , 2015 ) . `` No. 296 - ' Fear the Walking Dead ' and more '' . HitFix .
</item 2>

<item 3>
Fear the Walking Dead (season 1)
Fear the Walking Dead ( season 1 ) - wikipedia Fear the Walking Dead ( season 1 ) Jump to : navigation , search Fear the Walking Dead ( season 1 ) Home media
cover art Starring Kim Dickens Cliff Curtis Frank Dillane Alycia Debnam - Carey Elizabeth Rodriguez Mercedes Mason Lorenzo James Henrie Rubén Blades Country of
origin United States No. of episodes 6 Release Original network AMC Original release August 23 ( 2015 - 08 - 23 ) -- October 4 , 2015 ( 2015 - 10 - 04 ) Season
chronology Next → Season 2 List of Fear the Walking Dead episodes The first season of Fear the Walking Dead , an American horror - drama television series on
AMC , premiered on August 23 , 2015 , and concluded on October 4 , 2015 , consisting of six episodes . The series is a companion series and prequel to The
Walking Dead , which is based on the comic book series of the same name by Robert Kirkman , Tony Moore , and Charlie Adlard .
</item 3>

<item 4>
*Fear the Walking Dead* season 1, AMC’s six-episode prequel to *The Walking Dead*, aired August 23–October 4, 2015. It starred Kim Dickens, Cliff Curtis, Frank
Dillane, Alycia Debnam-Carey, Elizabeth Rodriguez, Mercedes Mason, Lorenzo James Henrie, and Rubén Blades. Reviews were generally favorable, though some
criticized its slow pacing; Metacritic scored it 66/100. The premiere drew
</item 4>

<item 5>
Fear the Walking Dead (season 1)
6 6 `` The Good Man '' Stefan Schwartz Robert Kirkman & Dave Erickson October 4 , 2015 ( 2015 - 10 - 04 ) 6.86 The group drives to the National Guard 's
headquarters to rescue Liza , Griselda , and Nick . Adams agrees to be their guide when let go by Travis . The group infiltrates the base after Daniel distracts
the guards by leading a horde of walkers from the arena . Travis , Madison , Daniel , and Ofelia go inside , while Alicia and Chris stay behind . Meanwhile ,
the walkers breach the perimeter defenses and swarm the base . Travis ' group reach the holding cells and set the detainees free before reuniting with Nick ,
Liza , and Strand . They try to escape through the medical ward , where they discover Dr. Exner has euthanized all of the patients . Dr. Exner tells them of an
escape route before presumably committing suicide . Before they can escape , the group encounters Adams , who shoots Ofelia in the arm . Enraged , Travis
brutally beats Adams and leaves him for dead .
</item 5>

<item 6>
Fear the Walking Dead (season 1)
Alicia and Chris get drunk in and vandalize the abandoned home of a wealthy family . Strand recruits Nick for an escape plot . Travis convinces Moyers ' squad
to take him to the hospital to check on his friends . While en route , Moyers encourages Travis to shoot a zombie , but Travis is emotionally unable to pull the
trigger . The soldiers stop to assist another squad in a building infested by zombies , and most of those soldiers , including Moyers , are overcome . The few
survivors flee and drop off Travis near the Safe Zone . Travis learns that Daniel tortured Adams into revealing what `` Cobalt '' means : in the morning , all
civilians will be killed , and the guardsmen will evacuate the city . Griselda dies of septic shock at the hospital ; Liza shoots her brain to prevent
reanimation . Daniel visits a nearby sports arena to verify Adams ' story that it was sealed with 2,000 now - zombified civilians inside .
</item 6>

<item 7>
Fear the Walking Dead (season 1)
3 6.62 2.0 3.75 5.3 10.37 5 `` Cobalt '' September 27 , 2015 3.4 6.66 1.8 3.37 5.3 10.03 6 `` The Good Man '' October 4 , 2015 3.4 6.86 N / A N / A N / A N / A
Home media releases ( edit ) The first season was released on Blu - ray and DVD on December 1 , 2015 . A special edition version of the first season was
released on Blu - ray and DVD on March 22 , 2016 , with new bonus features , including deleted scenes , seven featurettes , and audio commentaries by cast and
crew , on all six episodes . References ( edit ) Jump up ^ Prudom , Laura ( August 5 , 2015 ) . `` ' Fear the Walking Dead ' Cast and Creators Talk Kickstarting
the Apocalypse '' . Variety . Retrieved August 12 , 2015 .
</item 7>

<item 8>
Fear the Walking Dead (season 1)
After Travis and Madison arrive , the zombified Calvin attacks them . Nick runs over Calvin repeatedly with Travis ' truck , and the three watch in disbelief as
the mutilated Calvin is still able to turn his head towards them . `` So Close , Yet So Far '' Adam Davidson Marco Ramirez August 30 , 2015 ( 2015 - 08 - 30 )
8.18 After the run - in with zombified Calvin , Nick , Madison , and Travis choose to flee to the desert , and they want Alicia , Liza , and Chris to follow .
Alicia finds Matt ill in his disheveled house . Travis arrives and sees a bite on Matt , who convinces Alicia to leave . The group returns to Madison 's home to
gather supplies . Nick suffers from heroin withdrawal , so Madison drives to her school to get him Oxycodone . There , she encounters Tobias scavenging food . A
zombified Artie tries to bite Tobias , so Madison kills Artie and drives Tobias home . Chris ' bus is trapped in a traffic jam caused by a zombie shooting by
the police .
</item 8>

<item 9>
Fear the Walking Dead (season 1)
TV by the Numbers . October 2 , 2015 . Retrieved March 27 , 2018 . Jump up ^ Lambert , David ( October 6 , 2015 ) . `` Fear the Walking Dead - Press Release
Announces ' The Complete 1st Season ' on Blu - ray , DVD '' . TVShowsOnDVD.com . Retrieved October 6 , 2015 . Jump up ^ Lambert , David ( January 20 , 2016 ) .
`` Fear the Walking Dead - ' The Complete 1st Season : Special Edition 's ' Press Release ! '' . TVShowsOnDVD.com . Retrieved January 21 , 2016 . External links
( edit ) Official website List of Fear the Walking Dead episodes on IMDb ( hide ) The Walking Dead Robert Kirkman Tony Moore Charlie Adlard Comic books The
Walking Dead Television series The Walking Dead Episodes season 1 5 6 7 8 Accolades Soundtrack Vol.
</item 9>

<item 10>
Fear the Walking Dead (season 1)
296 - ' Fear the Walking Dead ' and more '' . HitFix . Retrieved August 22 , 2015 . Jump up ^ Sepinwall , Alan ( August 20 , 2015 ) . `` Review : ' Fear the
Walking Dead ' goes back to the dawn of the zombie apocalypse '' . HitFix . Retrieved August 22 , 2015 . Jump up ^ Hibberd , James ( August 24 , 2015 ) . ``
Fear the Walking Dead premiere makes cable ratings history '' . Entertainment Weekly . Retrieved August 24 , 2015 . Jump up ^ Patten , Dominic ( August 24 ,
2015 ) . `` ' Fear The Walking Dead ' Debut Ratings Draw 10.1 M Viewers , Shatters Cable Records '' . Deadline.com . Retrieved August 24 , 2015 . Jump up ^
Kissell , Rick . `` ' Fear the Walking Dead ' Premiere Powers AMC Global to Record Ratings '' . Variety . Retrieved August 28 , 2015 .
</item 10>

<item 11>
Fear the Walking Dead (season 1)
1 Talking Dead Fear the Walking Dead Episodes season 1 Web series The Walking Dead Torn Apart Cold Storage Fear the Walking Dead Flight 462 Miscellaneous Video
games Season One `` 400 Days '' Two Michonne Three : A New Frontier Other games Survival Instinct Road to Survival Rides The Walking Dead : The Ride Novels Rise
of the Governor The Road to Woodbury The Fall of the Governor Descent Invasion Search and Destroy Return to Woodbury Characters Lists Comic book series
Television series Aaron Alden Amy Jessie Anderson Andrea Axel Tara Chambler Clementine Daryl Dixon Merle Dixon Dwight Rosita Espinosa Lee Everett King Ezekiel
Abraham Ford Gareth The Governor Gregory Beth Greene Hershel Greene Maggie Greene Carl Grimes Lori Grimes Rick Grimes Dale Horvath Jadis Morgan Jones Lilly
Milton Mamet Caesar Martinez Deanna Monroe Paul `` Jesus '' Monroe Spencer Monroe Morales Michonne Negan Olivia The Prisoners Carol Peletier Sophia Peletier
Eugene Porter Glenn Rhee Lizzie and Mika Samuels Simon Gabriel Stokes Bob Stookey T - Dog Shane Walsh Sasha Williams Tyreese Williams Retrieved from ``
https://en.wikipedia.org/w/index.
</item 11>

<item 12>
Fear the Walking Dead (season 1)
Unable to reach a hospital , the group drives to Madison 's house , where Nick , Madison , and Alicia temporarily flee when the zombified Mr. Dawson attempts to
enter , attracted by the barking dog Nick had let in . Nick leads Madison and Alicia to the Trans ' house next door , where they take a shotgun . Travis arrives
and is attacked by Mr. Dawson , who is shot and killed by Daniel . All three families decide to stay the night and evacuate in the morning . Nurse Liza tends to
Griselda 's injured foot but notes that Griselda will die if not treated by a doctor . Ofelia tells Daniel they should flee with Travis , but Daniel insists his
family can survive alone and will join his cousin later . The next morning , as the Clarks and Manawas start driving away , the National Guard arrives and
quarantines the block . While Travis says , `` It 's going to get better , '' Daniel laments that it 's , `` too late , '' as he watches a guardsman mark the
neighboring house .
</item 12>

<item 13>
The Walking Dead (comic book)
The TV show is loosely inspired by the comic , introducing new characters and deviating from the comic in certain plot points . The fifth season premiered on
October 12 , 2014 , with Scott M. Gimple as the show 's third showrunner . Gimple has said that he would stay closer in line to the comic book series events ``
as much as possible '' , but ultimately remix stories with certain characters , referencing original characters introduced to the show and deceased characters
alive in the comic book as a reason for this . Robert Kirkman himself has mentioned that the series will follow much closer to the comic series with Gimple 's
run . A companion television series , titled Fear The Walking Dead , debuted on AMC on August 23 , 2015 . The series features new original characters , and it
is set in the city of Los Angeles , California starting prior to the zombie apocalypse . It explores these new characters as the apocalypse begins . The series
was created by Robert Kirkman and Dave Erickson , with Erickson serving as showrunner for the series . AMC ordered the series for a two - season commitment ,
with the first season consisting of six episodes .
</item 13>

<item 14>
Fear the Walking Dead (season 1)
The site 's critical consensus reads , `` Fear the Walking Dead recycles elements of its predecessor , but it 's still moody and engrossing enough to compete
with the original . '' On Metacritic , the season has a score of 66 out of 100 , based on 33 critics , indicating `` generally favorable reviews '' . Elisabeth
Vincentelli of the New York Post rated the first two episodes three out of four stars , stating that `` ( They ) are creepily suspenseful -- they 're great
examples of how effective a slow pace and a moody atmosphere can be . '' Another positive review of the first episode came from Ken Tucker of Yahoo TV , who
wrote , `` Fear the Walking Dead is a mood piece , more artful than the original series '' and that the cast is `` terrific '' . Tim Goodman of The Hollywood
Reporter gave an average review , writing , `` The 90 - minute first episode and the hour - long second episode are , while not actually boring , certainly less
magnetic than the original . ''
</item 14>

<item 15>
Fear the Walking Dead (season 1)
wikipedia.org/w/index.php?title=Fear_the_Walking_Dead_(season_1)&oldid=837557186 '' Categories : Fear the Walking Dead 2015 American television seasons Hidden
categories : Official website not in Wikidata Talk Contents About Wikipedia Français Italiano Português Edit links This page was last edited on 21 April 2018 ,
at 16 : 04 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 15>

<item 16>
Fear the Walking Dead (season 1)
overall No. in season Title Directed by Written by Original air date U.S. viewers ( millions ) `` Pilot '' Adam Davidson Robert Kirkman & Dave Erickson August
23 , 2015 ( 2015 - 08 - 23 ) 10.13 Nick awakens in a heroin den in an abandoned church , to find his girlfriend Gloria eating a corpse . While fleeing , he is
hit by a car and hospitalized . The doctor tells Madison and Travis that Nick 's claims about the incident are heroin hallucinations , but Travis believes Nick
after visiting the church himself . Alicia becomes more worried about Nick 's chemical dependency . The next day , school closes early due to the high levels of
absenteeism and rumors of an epidemic . Nick escapes from the hospital and meets with Calvin , hoping to learn if the drugs Calvin sold him caused him to
hallucinate in the church . Calvin tries to kill Nick to prevent him from exposing Calvin as a drug dealer or impugning the quality of his drugs . In the
ensuing struggle , Calvin is mortally shot . After Travis and Madison arrive , the zombified Calvin attacks them .
</item 16>

<item 17>
Fear the Walking Dead (season 1)
Chris ' bus is trapped in a traffic jam caused by a zombie shooting by the police . He films the event and joins in a protest against that and other recent
fatal police shootings , when Travis and Liza meet up with him . A riot erupts after police shoot down another zombie , but the three Manawas find refuge with
the Salazars in their gated barbershop - home . Travis tells Madison to take the kids to the desert without him ; he will catch up . Alicia witnesses her
zombified neighbor , Mr. Dawson , attacking Mrs. Cruz across the street , but Madison prevents her from intervening . The group inside the barbershop remains
trapped , while the riot outside intensifies . `` The Dog '' Adam Davidson Jack LoGiudice September 13 , 2015 ( 2015 - 09 - 13 ) 7.19 While a riot rages outside
, a mob sets fire to the store adjoining the barbershop , forcing the Salazars and Manawas to flee . The group reaches Travis ' truck and escapes , but not
before Griselda is injured by a collapsing scaffold .
</item 17>

<item 18>
Fear the Walking Dead (season 1)
Dr. Exner determines that Liza is not technically a nurse . Daniel warns Madison of his El Salvador experience , when the sick were taken under the guise of
receiving hospitalization but instead killed . Soldiers take Griselda and Nick to a hospital , but Nick 's family protests his departure . Liza agrees to go to
assist the medical team , despite not wanting to leave her son . Travis retreats to the roof and sees the signal from the Dead Zone . Seconds later , he sees
and hears gunfire , followed by darkness . 5 5 `` Cobalt '' Kari Skogland David Wiener September 27 , 2015 ( 2015 - 09 - 27 ) 6.66 In a military cell , Strand
bribes a guardsman to save feverish Nick from being moved . Liza helps Dr. Exner with patients at the hospital . Chris is devastated that Liza left voluntarily
to help at the hospital , but Travis promises to bring her back . Madison discovers Daniel detaining Adams in the Trans ' basement . Alicia and Chris get drunk
in and vandalize the abandoned home of a wealthy family .
</item 18>

<item 19>
Fear the Walking Dead (season 1)
Variety . Retrieved August 12 , 2015 . Jump up ^ Patten , Dominic ( July 31 , 2015 ) . `` ' Fear The Walking Dead ' Producer Teases Link To ' Walking Dead ' As
Season 2 Episode Order Set -- TCA '' . Deadline.com . Retrieved August 1 , 2015 . Jump up ^ Ausiello , Michael ( March 9 , 2015 ) . `` AMC 's Walking Dead
Spinoff Snags Two - Season Order , Premiere Date '' . TVLine . Retrieved March 9 , 2015 . ^ Jump up to : Kondolojy , Amanda ( August 25 , 2015 ) . `` Sunday
Cable Ratings : ' Fear the Walking Dead ' Tops Night + ' Talking Dead ' , ' Naked & Afraid ' , ' Rick & Morty ' , & More '' . TV by the Numbers . Retrieved
August 25 , 2015 . ^ Jump up to : Bibel , Sara ( September 1 , 2015 ) .
</item 19>

<item 20>
Fear the Walking Dead (season 1)
`` Not Fade Away '' Kari Skogland Meaghan Oppenheimer September 20 , 2015 ( 2015 - 09 - 20 ) 6.62 Days after the National Guard quarantines the neighborhood
into a Safe Zone , residents try to live normally . Tensions build under the military rule . Madison is stressed by extra work caused by her home 's being
overcrowded and Travis ' new role as civilian liaison . Chris shows a video to Travis and Madison of a light signaling from the Dead Zone . Travis talks Doug
into getting mental help . Liza medically helps neighbors . Nick steals morphine from Hector via IV drip . Ofelia kisses Adams , who was unable to get Griselda
's medicine . Madison exchanges signals with the flashing light in the Dead Zone . She sneaks outside the fence to investigate and finds evidence that the
guardsmen killed civilians , even the uninfected . Travis learns that Doug has been hospitalized for his mental issues . Dr. Exner determines that Liza is not
technically a nurse .
</item 20>
=== END ITEM id=20eb3c8226e080d0 ===
