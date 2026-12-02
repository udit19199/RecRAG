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

=== ITEM id=3b0d8ab0eb901341 ===
Gold sentences and facts:
Sentence 0: Mumbai ( Marathi : मुंबई ) , from Bombay , renamed in 1995
  Fact 0.0: Mumbai has the Marathi name मुंबई.
  Fact 0.1: Mumbai was previously named Bombay.
  Fact 0.2: Mumbai was renamed in 1995.

Retrieved items:
<item 1>
Renaming of cities in India
Even ( Romanised ) English spellings in long and wide use often vary depending upon which government department or agency uses them . To the point , a few
examples are Quilandy vs. Koyilandy , Canannore vs. Kannur , and Rangiya vs. Rangia . Different departments of the government may have used official spellings
in use at the time , while locations associated with Indian railways mostly maintained British - era spellings . The confusion inherent in such variations has
often resulted in serious consequences like people having two `` different '' addresses ( theoretically designating the same place ) in their official records
leading to legal disputes , or one house having residents of different house addresses due to differing place names .
</item 1>

<item 2>
Renaming of cities in India
Renaming of cities in India - Wikipedia Renaming of cities in India Jump to : navigation , search The renaming of cities in India started in 1947 following the
end of the British imperial period . Several changes were politically controversial , and not all proposed changes were implemented . Each had to be approved by
the central government in New Delhi . The renaming of states and territories in India has also taken place , but until recently with actual substantial name
changes in both local language and in English such as the old British state name of Travancore - Cochin to Kerala ( 1956 ) . The most notable recent exceptions
are Indian English spelling - changes of Orissa to Odisha ( March 2011 ) and the Union Territory of Pondicherry ( which includes the City of Pondicherry ) to
Puducherry .
</item 2>

<item 3>
Renaming of cities in India
At this time , for example , Travancore - Cochin was renamed Kerala . Later state name changes include the reorganisation of Madhya Bharat into Madhya Pradesh
in 1959 ; and the renamings of the Madras State to Tamil Nadu in 1969 , of the Mysore State to Karnataka in 1973 , and of Uttaranchal to Uttarakhand in 2007 .
Name changes have varied with respect to the levels of language at which they have been applied , and also accepted . Some of these local name changes were
changes made in all languages : the immediate local name , and also all India 's other languages . An example of this is the renaming of predominantly Hindi -
speaking Uttaranchal ( Hindi : उत्तराञ्चल ) to a new local Hindi name ( Hindi : उत्तराखण्ड Uttarakhand ) . Other changes were only changes in some of the
indigenous languages .
</item 3>

<item 4>
Renaming of cities in India
Slate.com . Retrieved 2012 - 08 - 15 . Jump up ^ ( 1 ) Jump up ^ Deccan Herald : Centre clears change in names of Karna cities , Belgaum now Belagavi Jump up ^
Times of India : Karnataka cities get new names Jump up ^ Temples and legends of Himachal Pradesh - Page 38 Pranab Chandra Roy Choudhury - 1981 `` Mandi takes
the name from Mandavya . The name of the place was first Mandav Nagar and then corrupted into Mandi . '' Jump up ^ Gazetteer of the Nellore District : Brought
Up to 1938 - Page 151 Government Of Madras Staff , Government of Madras - 1942 `` ... of the Ramayana ( 2000 -- 1500 BC ) was a dense jungle , while the town of
Nellore , which came into existence only several centuries later , was known as Simhapuri ( Lion 's town ) , from the supposed existence of lions in the
adjacent forests . '' Jump up ^ `` Goa to become Govapuri '' .
</item 4>

<item 5>
Renaming of cities in India
Madhya Bharat → Madhya Pradesh ( 1 November 1959 ) Madras State → Tamil Nadu ( 14 January 1969 ) Mysore State → Karnataka ( 1 November 1973 ) Uttaranchal →
Uttarakhand ( 1 January 2007 ) Orissa → Odisha ( 4 November 2011 ) Cities ( edit ) Notable city names that were officially changed by legislation after
independence include : Jabalpur ( Hindi : जबलपुर ) , from Jubbulpore , respelled in 1947 Jajmau ( Hindi : जाजमऊ ) , from Jajesmow , respelled in 1948 Kanpur (
Hindi : कानपुर ) , from Cawnpore , respelled in 1948 Vadodara ( Gujarati : વડોદરા ) , from Baroda , respelled in 1974 Thiruvananthapuram ( Malayalam :
തിരുവനന്തപുരം ) , from Trivandrum ,
</item 5>

<item 6>
Renaming of cities in India
Jump up ^ Calcutta : A Cultural and Literary History - Page 3 Krishna Dutta - 2003 `` nationalist stance , like Bombay , which changed its name to Mumbai , or
Madras , which has become the unrecognisable Chennai , Calcutta has preferred a comparatively minor name change , which frankly is a bit of a multicultural
mishmash . '' Jump up ^ `` David Rumsey : Geographical Searching with MapRank Search ( beta ) '' . Rumsey.mapranksearch.com . Retrieved 2012 - 08 - 15 . Jump up
^ Beam , Christopher ( 2006 - 07 - 12 ) . `` How Bombay became Mumbai . - Slate Magazine '' . Slate.com . Retrieved 2012 - 08 - 15 .
</item 6>

<item 7>
Renaming of cities in India
Other changes were only changes in some of the indigenous languages . For example , the renaming of the Madras Presidency to Madras State in 1947 and then Tamil
Nadu in 1969 required non-Tamil speakers to change from an approximation of the British name ( Tamil : மதராஸ் மாகாணம் Madras Presidency , then Madras State
Tamil : மதராஸ் மாநிலம் ) to a native Tamil name ( Tamil : தமிழ்நாடு Tamil Nadu , `` Tamil land '' ) . In general , changes to the local names of cities in the
indigenous languages are less common . However , a change in English may sometimes also be a reflection of changes in other Indian languages other than the
specific local one .
</item 7>

<item 8>
Renaming of cities in India
from Cannanore Kollam , from Quilon Koyilandy , from Quilandi Kozhikode , from Calicut Kumbakonam from ancient name Kudanthai Mayiladuthurai from Mayavaram
ancient name Mayuram Narmada , from Nerbudda Nagaon ( Assamese : নগাওঁ ) , from Nowgong Palakkad , from Palghat Panaji , from Panjim Pune , from Poona
Ramanathapuram , from Ramnad Sagar , from Saugor Shimla , from Simla Thalassery , from Tellicherry Thanjavur , from ancient name Tanjore Thoothukudi , from
Tuticorin Thrissur , from Trichur Tindivanam , from Tinthirivanam Tiruchirapalli , from Trichinopoly and its short form Trichy Tirunelveli , from Tinnevelly
Tiruvallikeni , from Triplicane Udhagamandalam , from Ootacamund and its short form Ooty Viluppuram ,
</item 8>

<item 9>
Renaming of cities in India
from Ootacamund and its short form Ooty Viluppuram , from Vizhupparaiyar And Vizhimaa Nagaram Varanasi , from Benares Vatakara , from Badagara Virudhachalam ,
from Vriddhachalam ancient name Thirumudhukundram Vijayawada , from Bejawada Visakhapatnam , from Waltair , and before that Vizagapatnam and its short form
Vizag Town names that derive from ancient names : Mandi , derived from Mandav Nagar Nellore , in ancient times Simhapuri Proposed changes ( edit ) Several other
changes have been proposed for states and towns . States and Union territories ( edit ) Goa to Govapuri Kerala to Keralam Nagaland to Naganchi West Bengal to
Bengal Towns ( edit ) Ahmedabad to Karnavati Allahabad to Prayagraj Aurangabad to Sambhajinagar Bhopal to Bhojpal Hyderabad to Bhagyanagar Mahabubabad to
Manukota Mahbubnagar to Palamuru Need for unification of spelling ( edit ) India has various local languages .
</item 9>

<item 10>
Renaming of cities in India
Contents ( hide ) 1 Renaming in local languages 2 Renaming in English 2.1 Change in official English spelling 2.2 Realignment of the official Indian English
name to an alternative local name 2.3 Adoption of name changes in India and overseas 3 Important examples 3.1 States 3.2 Cities 4 Proposed changes 4.1 States
and Union territories 4.2 Towns 5 Need for unification of spelling 6 See also 7 References 8 External links Renaming in local languages ( edit ) In the
post-colonial era , several Indian states ' names were changed . Some of these changes coincided with the States Reorganisation Act of 1956 , a major reform of
the boundaries of India 's states and territories that organised them along linguistic lines . At this time , for example , Travancore - Cochin was renamed
Kerala .
</item 10>

<item 11>
Renaming of cities in India
from Trivandrum , respelled in 1991 Mumbai ( Marathi : मुंबई ) , from Bombay , renamed in 1995 Kochi ( Malayalam : കൊച്ചി ) , from Cochin , respelled in 1996
Chennai ( Tamil : சென்னை ) , from Madras , renamed in 1996 Kolkata ( Bengali : কলকাতা ) , from Calcutta , respelled in 2001 Kadapa ( Telugu : కడప ) , from
Cuddapah , respelled in 2005 Puducherry ( Tamil : புதுச்சேரி ) , from Pondicherry , renamed in 2006 Bengaluru ( Kannada : ಬೆಂಗಳೂರು ) , from Bangalore ,
</item 11>

<item 12>
Renaming of cities in India
from Bangalore , respelled in 2007 Belagavi from Belgaum in 2014 Tumakuru from Tumkur in 2014 Hubballi from Hubli in 2014 Shivamogga from Shimoga in 2014
Hosapete from Hospet in 2014 Mysuru from Mysore in 2014 Kalaburagi from Gulbarga in 2014 Chikkamagaluru from Chikmagalur Vijapura from Bijapur in 2014 Ballari
from Bellary in 2014 Mangaluru from Mangalore in 2014 Rajahmahendravaram from Rajahmundry in 2015 Gurugram from Gurgaon in 2016 For others , by state order ,
see list of renamed Indian cities and states . Alappuzha , from Alleppey Guwahati ( Assamese : গুৱাহাটী ) , from Gauhati Indore , from Indhur Kanchipuram from
Kāñci - pura And Conjevaram Kannur , from Cannanore Kollam ,
</item 12>

<item 13>
Renaming of cities in India
It is an indigenizing toponymic '' Jump up ^ Reserve Bank of India 's instructions for banks & banking operations Reserve Bank of India 2001 Page 713 `` The new
name `` Mumbai '' should be reflected in both English and Hindi and the change in name is to be brought about in all official communications , name plates ,
sign boards , office seals , rubber stamps , etc . '' Jump up ^ Perveez Mody The Intimate State : Love - Marriage and the Law in Delhi Page 59 - 2008 ``
Throughout this book , I refer to India 's commercial capital as Bombay rather than Mumbai ... I am well aware of the name - change effected by an Act of the
Indian Parliament in 1997 that made the city officially ' Mumbai ' ... It is the same convention I adopt when referring to Calcutta rather than Kolkata . ''
Jump up ^ Pingali Sailaja Indian English Page 16 2009 `` Bombay is now called Mumbai , Madras is now Chennai and Calcutta is Kolkata , in an attempt to
de-anglicise them . In this work , the earlier names are retained since these names were used during the period that we mostly cover . ''
</item 13>

<item 14>
Renaming of cities in India
Jump up ^ `` Goa to become Govapuri '' . Jump up ^ `` Nagaland to be renamed '' . Aaj Tak . Jump up ^
http://www.dailypioneer.com/state-editions/lucknow/allahabad-all-set-to-get-new-name.html Jump up ^ TNN , Dec 18 , 2006 , 02.42 am IST ( 2006 - 12 - 18 ) . ``
Now , Indore to become Indur , Bhopal Bhojpal - The Times of India '' . The Times of India . Retrieved 2010 - 11 - 04 . CS1 maint : Multiple names : authors
list ( link ) Jump up ^ http://www.igovernment.in/opinion/41631/merging-npr-uid?source=igov External links ( edit ) Renaming roads : A ' meaningless ' exercise
12 Cities in Karnataka get a name change India 's Bangalore in name change Shashi Tharror : Becoming Bengaloorued Retrieved from ``
https://en.wikipedia.org/w/index.
</item 14>

<item 15>
Renaming of cities in India
In the early years after Indian independence , many name changes were effected in northern India for English spellings of Hindi place names that had simply been
romanised inconsistently by the British administration -- such as the British spelling `` Jubbulpore , '' renamed `` Jabalpur '' ( जबलपुर ) among the first
changes in 1947 . These changes did not generate significant controversy . More recent and high - profile changes -- including renaming such major cities as
Calcutta to Kolkata -- have generated greater controversy . Since independence , such changes have typically been enacted officially by legislation at local or
national Indian government level , and may or may not then be adopted by the Indian media , particularly the influential Indian press . In the case of smaller
towns and districts which were less notable outside and inside India , and where a well known English name ( or exonym ) could not be said to exist , older
spellings used under British India may not have had any specific legislation other than changes in practice on the romanisation of indigenous Indian language
names .
</item 15>

<item 16>
Renaming of cities in India
Many people argue that such confusion can lead to indeterminate and / or unintended consequences See also ( edit ) India portal List of renamed Indian cities
and states Renaming in South Africa References ( edit ) Jump up ^ India and the World Bank : The Politics of Aid and Influence - Page 126 Jason A. Kirk - 2011
`` Orissa ( Note : This state was officially renamed Odisha in March 2011 ) '' Jump up ^ The Hindu Nationalist Movement and Indian Politics , 1925 to the 1990s
. - Page 134 Christophe Jaffrelot 1999 - `` The new state included Madhya Bharat , the Bhopal region , the former Vindhya Pradesh , Mahakoshal and Chhattisgarh
( the last two regions forming the Hindi - speaking parts in the former Madhya Pradesh ; see map , pp. xxii - xxiii ) . '' Jump up ^ Mira Kamdar Planet India :
How the Fastest Growing Democracy Is Transforming ... 2007 Author 's introduction Page xi `` India 's information - technology capital 's new name , should it
be adopted , will mean `` town of boiled beans . ''
</item 16>

<item 17>
Renaming of cities in India
Realignment of the official Indian English name to an alternative local name ( edit ) Aside from changes to the official English spellings of local names there
have also been renaming proposals to realign the official name , hence the English name with an alternative local name . Ethnically sensitive examples include
the proposals by the Bharatiya Janata Party ( 1990 , 2001 ) to rename Ahmedabad to Karnavati and Allahabad to Prayag . These two proposals are changes from the
Muslim ( or Mughal ) name to a Hindu native name . These can be represented as a change from Urdu language to Hindi language , but since the two languages are
variants of Hindustani the proposal is effectively a cultural and ethno - religious proposal rather than a linguistic one . Adoption of name changes in India
and overseas ( edit ) Official name changes naturally take place quickly if not immediately in official government sources . Adoption may be slower among the
media in India and abroad , and among Indian authors . Important examples ( edit ) Main article : List of renamed places in India States ( edit ) Travancore -
Cochin → Kerala ( 1 November 1956 ) .
</item 17>

<item 18>
Renaming of cities in India
The name changes are not without controversy among Indians . In several instances , the name change represents a struggle between a cosmopolitan elite and a
local , regional - language populace over defining the city in ways that go far beyond a simple change of name . '' Jump up ^ Steven I. Wilkinson Votes and
Violence : Electoral Competition and Ethnic Riots in India 2006 Page 23 `` The BJP proposed in 1990 and 2001 that Ahmedabad be renamed `` Karnavati . '' Hindu ,
June 1 1 , 2001 . Similar proposals have been made to rename Allahabad `` Prayag . '' Jump up ^ Cosmopolitanism - Page 73 Carol A. Breckenridge , Sheldon
Pollock , Homi K. Bhabha - 2002 `` In one sense , the decision to officialise the name Mumbai is part of a widespread Indian pattern of replacing names
associated with colonial rule with names associated with local , national , and regional heroes .
</item 18>

<item 19>
Renaming of cities in India
For example , the change of Madras ( Tamil : மதராஸ் Madras ) to Chennai ( Tamil : சென்னை Chennai ) was reflected in many of India 's languages , and
incidentally in English , while the Tamil endonym had always been Chennai and remained unaffected by the change . Renaming in English ( edit ) Change in
official English spelling ( edit ) The renaming of cities is often specifically from English to Indian English in connection with that dialect 's internal
reforms . In other words , the city itself is not actually renamed in the local language , and the local name ( or endonym ) in the indigenous languages of
India does not change , but the official spelling in Indian English is amended . An example is the change from English `` Calcutta '' to English `` Kolkata ''
-- the local Bengali name ( কলকাতা Kôlkata ) did not change . Such changes in English spelling may be in order to better reflect a more accurate phonetic
transliteration of the local name , or may be for other reasons .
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
=== END ITEM id=3b0d8ab0eb901341 ===

=== ITEM id=77ae4344f2c3bbe9 ===
Gold sentences and facts:
Sentence 0: The book became an instant hit , and the online version received about 20 million views as of 2009 ; many online readers requested a printed version . Kinney had agreed , and in April 2007 , Diary of a Wimpy Kid was published . To date , twelve Wimpy Kid books have been released , plus one do - it - yourself book and two movie diaries . In April 2009 , TIME named Kinney one of The World 's Most Influential People .
  Fact 0.0: The book became an instant hit.
  Fact 0.1: The online version of the book received about 20 million views as of 2009.
  Fact 0.2: Many online readers requested a printed version of the book.
  Fact 0.3: Kinney agreed to a printed version of the book.
  Fact 0.4: Diary of a Wimpy Kid was published in April 2007.
  Fact 0.5: To date, twelve Wimpy Kid books have been released.
  Fact 0.6: To date, one do-it-yourself Wimpy Kid book has been released.
  Fact 0.7: To date, two Wimpy Kid movie diaries have been released.
  Fact 0.8: In April 2009, TIME named Kinney one of The World's Most Influential People.
Sentence 1: # Title Date ISBN Diary of a Wimpy Kid April 1 , 2007 ISBN 978 - 0 - 8109 - 9313 - 6 The introduction to the series introduces the protagonist , Greg Heffley , his best friend Rowley , his middle school problems , Halloween , and the Cheese Touch . Rodrick Rules February 1 , 2008 ISBN 978 - 0 - 8109 - 9473 - 7 Greg must stop Rodrick from revealing the secrets that had happened last summer . The Last Straw January 13 , 2009 ISBN 978 - 0 - 8109 - 7068 - 7 When Greg 's father threatens to send Greg to a military academy , Greg must find a way to prevent this from happening . Dog Days October 12 , 2009 ISBN 978 - 0 - 8109 - 8391 - 5 Summer is here , but when the family has not that much money to go to the beach ( money is tight at that time ) , it might not be the best summer ever . 5 The Ugly Truth November 9 , 2010 ISBN 978 - 0 - 8109 - 8491 - 2 Greg is growing up , and he will have to face the challenges of this period ( like changing dentists , and a school lock - in ) . 6 Cabin Fever November 15 , 2011 ISBN 978 - 1 - 4197 - 0223 - 5 The family is stranded in the house as snow begins to fall . 7 The Third Wheel November 13 , 2012 ISBN 978 - 1 - 4197 - 0584 - 7 The Valentine 's Day dance is coming up , and Greg has no one go with . But when Michael Sampson ( Abigail 's date ) will not be going , things turn around . 8 Hard Luck November 5 , 2013 ISBN 978 - 1 - 4197 - 1132 - 9 Greg 's friend count is dropping as Rowley now has a girlfriend , named Abigail ( continuing the last book ) . 9 The Long Haul November 4 , 2014 ISBN 978 - 1 - 4197 - 1189 - 3 This is the family 's second summer trip , but instead , it 's a road trip . But with the Heffleys , you know what to expect from this disaster . 10 Old School November 3 , 2015 ISBN 978 - 1 - 4197 - 1701 - 7 The neighborhood is going to cut electricity for the weekend , and as the family 's car has a fender bender , it forces Greg to go to the farm trip . Will Greg survive the electricity - free days ? 11 Double Down November 1 , 2016 ISBN 978 - 1 - 4197 - 2344 - 5 Greg 's mom wants him to do something else than video games , so he makes a movie in collaboration with Rowley and joins the music program . 12 The Getaway November 7 , 2017 ISBN 978 - 1 - 4197 - 2545 - 6 Instead of celebrating the holidays at home , Greg and his family head on a tropical vacation to a resort . But what first starts as an relaxing trip , later turns into a Christmas nightmare . Will Greg be able to turn this vacation around ?
  Fact 1.0: Diary of a Wimpy Kid was released on April 1, 2007, with ISBN 978-0-8109-9313-6.
  Fact 1.1: The introduction to the Diary of a Wimpy Kid series introduces the protagonist Greg Heffley, his best friend Rowley, his middle school problems, Halloween, and the Cheese Touch.
  Fact 1.2: Rodrick Rules was released on February 1, 2008, with ISBN 978-0-8109-9473-7.
  Fact 1.3: In Rodrick Rules, Greg must stop Rodrick from revealing the secrets that happened last summer.
  Fact 1.4: The Last Straw was released on January 13, 2009, with ISBN 978-0-8109-7068-7.
  Fact 1.5: In The Last Straw, when Greg's father threatens to send Greg to a military academy, Greg must find a way to prevent this.
  Fact 1.6: Dog Days was released on October 12, 2009, with ISBN 978-0-8109-8391-5.
  Fact 1.7: In Dog Days, summer is here, but the family does not have much money to go to the beach, so it might not be the best summer ever.
  Fact 1.8: The Ugly Truth was released on November 9, 2010, with ISBN 978-0-8109-8491-2.
  Fact 1.9: In The Ugly Truth, Greg is growing up and will have to face the challenges of this period, like changing dentists and a school lock-in.
  Fact 1.10: Cabin Fever was released on November 15, 2011, with ISBN 978-1-4197-0223-5.
  Fact 1.11: In Cabin Fever, the family is stranded in the house as snow begins to fall.
  Fact 1.12: The Third Wheel was released on November 13, 2012, with ISBN 978-1-4197-0584-7.
  Fact 1.13: In The Third Wheel, the Valentine's Day dance is coming up and Greg has no one to go with.
  Fact 1.14: In The Third Wheel, things turn around when Michael Sampson, Abigail's date, will not be going.
  Fact 1.15: Hard Luck was released on November 5, 2013, with ISBN 978-1-4197-1132-9.
  Fact 1.16: In Hard Luck, Greg's friend count is dropping as Rowley now has a girlfriend, named Abigail.
  Fact 1.17: Hard Luck continues the story from The Third Wheel.
  Fact 1.18: The Long Haul was released on November 4, 2014, with ISBN 978-1-4197-1189-3.
  Fact 1.19: In The Long Haul, this is the family's second summer trip, and it is a road trip.
  Fact 1.20: Old School was released on November 3, 2015, with ISBN 978-1-4197-1701-7.
  Fact 1.21: In Old School, the neighborhood is going to cut electricity for the weekend.
  Fact 1.22: In Old School, the family's car has a fender bender, which forces Greg to go on the farm trip.
  Fact 1.23: Old School asks whether Greg will survive the electricity-free days.
  Fact 1.24: Double Down was released on November 1, 2016, with ISBN 978-1-4197-2344-5.
  Fact 1.25: In Double Down, Greg's mom wants him to do something other than video games, so he makes a movie in collaboration with Rowley.
  Fact 1.26: In Double Down, Greg joins the music program.
  Fact 1.27: The Getaway was released on November 7, 2017, with ISBN 978-1-4197-2545-6.
  Fact 1.28: In The Getaway, instead of celebrating the holidays at home, Greg and his family head on a tropical vacation to a resort.
  Fact 1.29: In The Getaway, what first starts as a relaxing trip later turns into a Christmas nightmare.
  Fact 1.30: The Getaway asks whether Greg will be able to turn the vacation around.
Sentence 2: Diary of a Wimpy Kid The logo of the series , appearing on the book covers , blogs , web comic , and the films . Diary of a Wimpy Kid Diary of a Wimpy Kid : Rodrick Rules Diary of a Wimpy Kid : The Last Straw Diary of a Wimpy Kid : Dog Days Diary of a Wimpy Kid : The Ugly Truth Diary of a Wimpy Kid : Cabin Fever Diary of a Wimpy Kid : The Third Wheel Diary of a Wimpy Kid : Hard Luck Diary of a Wimpy Kid : The Long Haul Diary of a Wimpy Kid : Old School Diary of a Wimpy Kid : Double Down Diary of a Wimpy Kid : The Getaway Author Jeff Kinney Country United States Language English Genre Realistic fiction Publisher Scholastic Publishing / Amulet Books / Puffin Books Published April 1 , 2007 -- present Media type Print ( hardback & paperback ) Audiobook E-book
  Fact 2.0: The logo of the Diary of a Wimpy Kid series appears on the book covers, blogs, web comic, and films.
  Fact 2.1: The Diary of a Wimpy Kid series includes the books Rodrick Rules, The Last Straw, Dog Days, The Ugly Truth, Cabin Fever, The Third Wheel, Hard Luck, The Long Haul, Old School, Double Down, and The Getaway.
  Fact 2.2: The Diary of a Wimpy Kid series was written by Jeff Kinney.
  Fact 2.3: The Diary of a Wimpy Kid series is from the United States.
  Fact 2.4: The Diary of a Wimpy Kid series is in English.
  Fact 2.5: The Diary of a Wimpy Kid series is in the realistic fiction genre.
  Fact 2.6: The Diary of a Wimpy Kid series is published by Scholastic Publishing, Amulet Books, and Puffin Books.
  Fact 2.7: The Diary of a Wimpy Kid series was published from April 1, 2007 to the present.
  Fact 2.8: The Diary of a Wimpy Kid series is available in print (hardback and paperback), as an audiobook, and as an e-book.

Retrieved items:
<item 1>
Diary of a Wimpy Kid (book series)
Will Greg be able to turn this vacation around ? Supplementary books ( edit ) Diary of a Wimpy Kid Do - It - Yourself Book ( published between Rodrick Rules and
The Last Straw ) is an activity book that features a blank section encouraging readers to keep their own journal in the style of the books . The Wimpy Kid Do -
It - Yourself Book : Extended Edition ( published after Wimpy Kid Movie Diary 2 and before Cabin Fever ) is the same book as the first Do - It - Yourself Book ,
but with extra 60 pages and 16 more full - color comics . The Wimpy Kid Movie Diary is a book about the making of the first film , which features stills and
brand - new illustrations . Jeff Kinney dedicated the book to the film 's main stars , Zachary Gordon and Robert Capron . The Wimpy Kid Movie Diary 2 : Rodrick
Rules is an updated version of the first book , now featuring stills from the second film Rodrick Rules , more new illustrations , and information on how the
second film was made .
</item 1>

<item 2>
Diary of a Wimpy Kid (book series)
7 The Third Wheel November 13 , 2012 ISBN 978 - 1 - 4197 - 0584 - 7 The Valentine 's Day dance is coming up , and Greg has no one go with . But when Michael
Sampson ( Abigail 's date ) will not be going , things turn around . 8 Hard Luck November 5 , 2013 ISBN 978 - 1 - 4197 - 1132 - 9 Greg 's friend count is
dropping as Rowley now has a girlfriend , named Abigail ( continuing the last book ) . 9 The Long Haul November 4 , 2014 ISBN 978 - 1 - 4197 - 1189 - 3 This is
the family 's second summer trip , but instead , it 's a road trip . But with the Heffleys , you know what to expect from this disaster .
</item 2>

<item 3>
Diary of a Wimpy Kid (book series)
All the main books are the journals of the main character , Greg Heffley . Befitting a teen 's diary , the books are filled with hand - written notes and simple
drawings of Greg 's daily adventures . Since the release of the online version in May 2004 , most of the books have garnered positive reviews and commercial
success . As of February 2008 , it has been purchased one million times . The first , second , fourth , and ninth installments have been adapted into films by
20th Century Fox . The website Poptropica released islands in the theme of Diary of a Wimpy Kid called Wimpy Wonderland and Wimpy Boardwalk , both of which
credit Kinney in an ambiguous contributor 's role .
</item 3>

<item 4>
Diary of a Wimpy Kid (book series)
, to turn Diary of a Wimpy Kid into a print series . The book became an instant hit , and the online version received about 20 million views as of 2009 ; many
online readers requested a printed version . Kinney had agreed , and in April 2007 , Diary of a Wimpy Kid was published . To date , twelve Wimpy Kid books have
been released , plus one do - it - yourself book and two movie diaries . In April 2009 , TIME named Kinney one of The World 's Most Influential People .
Chronology ( edit ) # Title Date ISBN Diary of a Wimpy Kid April 1 , 2007 ISBN 978 - 0 - 8109 - 9313 - 6 The introduction to the series introduces the
protagonist , Greg Heffley , his best friend Rowley , his middle school problems , Halloween , and the Cheese Touch . Rodrick Rules February 1 , 2008 ISBN 978 -
0 - 8109 - 9473 - 7 Greg must stop Rodrick from revealing the secrets that had happened last summer .
</item 4>

<item 5>
Diary of a Wimpy Kid (book series)
Contents ( hide ) 1 Background 2 Chronology 2.1 Supplementary books 2.2 Toys and games 2.3 Audiobooks 3 Characters 4 Achievements 4.1 Awards and honors 4.2
Commercial success 5 Films 6 Musical 7 References 8 External links Background ( edit ) In January 1998 , Diary of a Wimpy Kid officially began , when Kinney
brought up an idea about a middle - school weakling named Greg Heffley , who wrote about his personal life . In May 2004 , FunBrain and Kinney released an
online version of Diary of a Wimpy Kid . The website made daily entries until June 2005 . He worked on his book for almost eight years , before showing it to a
publisher in New York . In February 2006 , during the New York Comic Con , Jeff signed a multi book deal with publisher Harry N. Abrams , Inc. , to turn Diary
of a Wimpy Kid into a print series .
</item 5>

<item 6>
Diary of a Wimpy Kid (book series)
Diary of a Wimpy Kid Diary of a Wimpy Kid : Rodrick Rules Diary of a Wimpy Kid : The Last Straw Diary of a Wimpy Kid : Dog Days Diary of a Wimpy Kid : The Ugly
Truth Diary of a Wimpy Kid : Cabin Fever Diary of a Wimpy Kid : The Third Wheel Diary of a Wimpy Kid : Hard Luck Diary of a Wimpy Kid : The Long Haul Diary of a
Wimpy Kid : Old School Diary of a Wimpy Kid : Double Down Diary of a Wimpy Kid : The Getaway Author Jeff Kinney Country United States Language English Genre
Realistic fiction Publisher Scholastic Publishing / Amulet Books / Puffin Books Published April 1 , 2007 -- present Media type Print ( hardback & paperback )
Audiobook E-book Diary of a Wimpy Kid is a series of fiction books written by the American author and cartoonist Jeff Kinney . All the main books are the
journals of the main character , Greg Heffley .
</item 6>

<item 7>
Diary of a Wimpy Kid (book series)
Diary of a Wimpy Kid ( book series ) - Wikipedia Diary of a Wimpy Kid ( book series ) This is the latest accepted revision , reviewed on 22 April 2018 . Jump to
: navigation , search `` Diary of a Wimpy Kid ( series ) '' redirects here . For the film series , see Diary of a Wimpy Kid ( film series ) . Diary of a Wimpy
Kid The logo of the series , appearing on the book covers , blogs , web comic , and the films .
</item 7>

<item 8>
Diary of a Wimpy Kid (book series)
2007 ) Diary of a Wimpy Kid : Rodrick Rules ( February 1 , 2008 ) Diary of a Wimpy Kid : The Last Straw ( January 13 , 2009 ) Diary of a Wimpy Kid : Dog Days (
October 12 , 2009 ) Diary of a Wimpy Kid : The Ugly Truth ( November 9 , 2010 ) Diary of a Wimpy Kid : Cabin Fever ( November 15 , 2011 ) Diary of a Wimpy Kid :
The Third Wheel ( November 13 , 2012 ) Diary of a Wimpy Kid : Hard Luck ( November 5 , 2013 ) Diary of a Wimpy Kid : The Long Haul ( November 4 , 2014 ) Diary
of a Wimpy Kid : Old School ( November 3 , 2015 ) Diary of a Wimpy Kid : Double Down ( November 1 , 2016 ) Diary of a Wimpy Kid : The Getaway ( November 7 ,
</item 8>

<item 9>
Diary of a Wimpy Kid (book series)
ISBN 0 - 8109 - 9313 - 9 . ^ Jump up to : `` '' Diary of a Wimpy Kid ( 2010 ) '' on `` . Comingsoon.net . March 19 , 2010 . Retrieved May 7 , 2011 . ^ Jump up
to : `` Diary of a Wimpy Kid '' . FunBrain . Family Education Network . Retrieved March 5 , 2011 . Jump up ^ `` WIMPY 2 LAST '' . 3 November 2015 . Retrieved 6
March 2016 . Jump up ^ The 2009 TIME 100 : Jeff Kinney Time magazine 's 2009 list of The World 's Most Influential People Jump up ^ Kinney , Jeff . `` The Wimpy
Kid Movie Diary : The Next Chapter '' . Retrieved March 28 , 2017 . Jump up ^ Nickelodeon Kids ' Choice Awards , Nick.com Jump up ^ Dixler , Elsa . `` The New
York Times Best Sellers : Children 's Books '' . The New York Times .
</item 9>

<item 10>
Diary of a Wimpy Kid (book series)
USA Today , which ranks best sellers based on sales alone regardless of genre or intended audience , has listed Diary of a Wimpy Kid in its top 150 , peaking at
number 8 , for 141 weeks as of April 4 , 2010 . As of the same date , Rodrick Rules has been on the list for 117 weeks ( peaking at number 4 ) , The Last Straw
has been on the list for 65 weeks ( peaking at number 1 ) , Dog Days has been on the list for all 25 weeks of its publication ( peaking at number 1 ) , and The
Wimpy Kid Movie Diary has been listed for all three weeks of its publication , peaking at number 2 . The series has sold over 194 million books in more than 30
countries . The series has also generated over $500 million in revenue . Films ( edit ) Main article : Diary of a Wimpy Kid ( film series ) This section needs
to be updated . Please update this article to reflect recent events or newly available information .
</item 10>
=== END ITEM id=77ae4344f2c3bbe9 ===

=== ITEM id=915aa4e12a1ab18e ===
Gold sentences and facts:
Sentence 0: Hydrangea ( ; common names hydrangea or hortensia) is a genus of 70–75 species of flowering plants native to southern and eastern Asia (China, Japan, Korea, the Himalayas, and Indonesia) and the Americas.
  Fact 0.0: Hydrangea is a genus of flowering plants.
  Fact 0.1: Hydrangea's common names are hydrangea or hortensia.
  Fact 0.2: The Hydrangea genus has 70 to 75 species.
  Fact 0.3: Hydrangea plants are native to southern and eastern Asia.
  Fact 0.4: Hydrangea plants are native to China, Japan, Korea, the Himalayas, and Indonesia.
  Fact 0.5: Hydrangea plants are native to the Americas.
Sentence 1:  It contains, 13–18 species, but is best known for a single species, Jequirity ("A. precatorius").
  Fact 1.0: The subject of this sentence contains 13 to 18 species.
  Fact 1.1: The subject of this sentence is best known for a single species.
  Fact 1.2: That single species is Jequirity.
  Fact 1.3: Jequirity is also called A. precatorius.

Retrieved items:
<item 1>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 1>

<item 2>
Hydrangea macrophylla
Hydrangea macrophylla is a species of flowering plant in the family Hydrangeaceae, native to Japan.

 It is a deciduous shrub growing to 2 m tall by 2.5 m broad with large heads of pink or blue flowers in summer and autumn.

 Common names include bigleaf hydrangea, French hydrangea, lacecap hydrangea, mophead hydrangea, penny mac and hortensia.

 It is widely cultivated in many parts of the world in many climates.

 It is not to be confused with "H. aspera" 'Macrophylla'.
</item 2>

<item 3>
Hydrangea
Hydrangea ( ; common names hydrangea or hortensia) is a genus of 70–75 species of flowering plants native to southern and eastern Asia (China, Japan, Korea, the
Himalayas, and Indonesia) and the Americas.

 By far the greatest species diversity is in eastern Asia, notably China, Japan, and Korea.

 Most are shrubs 1 to 3 meters tall, but some are small trees, and others lianas reaching up to 30 m by climbing up trees.

 They can be either deciduous or evergreen, though the widely cultivated temperate species are all deciduous.
</item 3>

<item 4>
Broussaisia
Broussaisia arguta, the kanawao, is a species of perennial flowering plant in the "Hydrangea" family, Hydrangeaceae, that is endemic to Hawaiʻ i.

 It is the only species in the monotypic genus Broussaisia.
</item 4>

<item 5>
A botanical survey covers African Huernia, whose carrion-scented flowers attract flies; Asian water vegetable Oenanthe javanica; and many plant genera,
families, and species, with California botanist Samuel Parish commemorated in plant names. Nepenthes comprises about 150 Old World tropical pitcher plants,
especially diverse in Borneo, Sumatra, and the Philippines; monkeys drink pitcher rainwater, and several Bornean species and hybrids are noted. Other highlights
include a
</item 5>

<item 6>
Abrus canescens
Abrus canescens is a species of flowering plant belonging to the legume family, native to Africa.

 It is considered almost extinct.
</item 6>

<item 7>
Hydrangea serrata
Hydrangea serrata is a species of flowering plant in the family Hydrangeaceae, native to mountainous regions of Korea and Japan.

 Common names include mountain hydrangea and tea of heaven.

 Growing to 1.2 m tall and broad, it is a deciduous shrub with oval leaves and panicles of blue and pink flowers in summer and autumn (fall).

 It is widely cultivated as an attractive ornamental shrub throughout the world in areas with suitable climate and soil.
</item 7>

<item 8>
Abrus
Abrus is a genus of flowering plants in the pea family, Fabaceae and the only genus found in the tribe Abreae.

 It contains, 13–18 species, but is best known for a single species, Jequirity ("A. precatorius").

 The highly toxic seeds of that species are used to make jewellery.
</item 8>

<item 9>
The entries describe diverse plants and one crab genus. Mascarene Dictyosperma album, the wind-shedding “hurricane palm,” is widely cultivated but nearly
extinct in its native range. Canary Islands Adenocarpus viscosus grows above 1,800 m. Dregea vines occur in Africa and southern Asia; Duranta shrubs and trees
are ornamental, with D. erecta invasive in several regions. Tropical Dieffenbachia are popular houseplants
</item 9>

<item 10>
Hemigraphis
Hemigraphis is a genus of plants in the family Acanthaceae, consisting of about 30 species native to tropical Asia.

 "Hemigraphis" is sometimes included in the genus "Strobilanthes"
</item 10>

<item 11>
Hydrangea arborescens
Hydrangea arborescens, commonly known as smooth hydrangea, wild hydrangea, or sevenbark, is a species of flowering plant in the family Hydrangeaceae.

 It is a small- to medium-sized, deciduous shrub up to 3 m tall that is native to the eastern United States.
</item 11>

<item 12>
Hydrangea quercifolia
Hydrangea quercifolia, commonly known by its translation oakleaf hydrangea or oak-leaved hydrangea, is a species of flowering plant native to the Southeastern
United States, in woodland habitats from North Carolina west to Tennessee, and south to Florida and Louisiana.

 A deciduous shrub with white showy flower heads, it is a commonly grown garden plant.

 Numerous cultivars are available commercially.
</item 12>

<item 13>
Deutzia silvestrii
Deutzia silvestrii is a plant species in the family Hydrangeaceae.
</item 13>

<item 14>
Deutzia ningpoensis
Deutzia ningpoensis is a shrub in the family Hydrangeaceae.

 The species is endemic to China.

 It grows to between 1 and 2.5 metres high and produces panicles of white flowers from May to July in its native range.
</item 14>

<item 15>
Huernia is an African stem-succulent genus whose carrion-scented flowers attract flies. The Asian emerald ash borer devastates ash trees abroad. Oenanthe
javanica is an Asian water vegetable. California botanist Samuel Parish is commemorated by many plant names. Ardisia, Myrsine and Rapanea are Primulaceae
genera; Broughtonia is Caribbean orchids; Stephanocereus Brazilian cacti; Bognera a rare
</item 15>

<item 16>
Hydrangea paniculata
Hydrangea paniculata, the panicled hydrangea, is a species of flowering plant in the family Hydrangeaceae native to southern and eastern China, Korea, Japan and
Russia (Sakhalin).

 It was first formally described by Philipp Franz von Siebold in 1829.

 It is a deciduous shrub or small tree, 1 - tall by 2.5 m broad, growing in sparse forests or thickets in valleys or on mountain slopes.
</item 16>

<item 17>
Strobilanthes
Strobilanthes is a genus of about 350 species of flowering plants in the family Acanthaceae, mostly native to tropical Asia and Madagascar, but with a few
species extending north into temperate regions of Asia.

 Many species are cultivated for their 2-lipped, hooded flowers in shades of blue, pink, white and purple.

 Most are frost-tender and require protection in frost-prone areas.
</item 17>

<item 18>
Huernia
The genus Huernia (family Apocynaceae, subfamily Asclepiadoideae) consists of stem succulents from Eastern and Southern Africa, first described as a genus in
1810.

 The flowers are five-lobed, usually somewhat more funnel- or bell-shaped than in the closely related genus "Stapelia", and often striped vividly in contrasting
colours or tones, some glossy, others matt and wrinkled depending on the species concerned.

 To pollinate, the flowers attract flies by emitting a scent similar to that of carrion.

 The genus is considered close to the genera "Stapelia" and "Hoodia".

 The name is in honour of Justin Heurnius (1587–1652) a Dutch missionary who is reputed to have been the first collector of South African Cape plants.

 His name was actually mis-spelt by the collector.
</item 18>

<item 19>
Hydrangea heteromalla
Hydrangea heteromalla is a species of "Hydrangea" flower, native to the Himalayas and China.

 Average height is 10'-15' with inflorescences that are 5"-8" across and bloom May-June,full flowering only occurs in full sun.Is a very adaptable plant that is
hardy to USDA zones (4)5-7.

 This plant is seldom seen in American gardens although there is nice specimen at the Hillier Arboretum.
</item 19>

<item 20>
Duranta
Duranta is a genus of flowering plants in the verbena family, Verbenaceae.

 It contains 17 species of shrubs and small trees that are native from southern Florida to Mexico and South America.

 They are commonly cultivated as hedges and ornamental plants.
</item 20>
=== END ITEM id=915aa4e12a1ab18e ===

=== ITEM id=64c9a76a877cd54c ===
Gold sentences and facts:
Sentence 0: With the Intertropical Convergence Zone ( ITCZ ) swinging northward over West Africa from the Southern Hemisphere in April , heavy showers coming from pre-monsoonal convective clouds mainly in the form of squall lines also known as the north easterlies formed mainly as a result of the interactions of the two dominant airmasses in Nigeria known as the Maritime tropical ( south westerlies ) and the Continental tropical ( north easterlies ) , begins in central Nigeria while the Monsoons from the south atlantic ocean arrives in central Nigeria in July bringing with it high humidity , heavy cloud cover and heavy rainfall which can be daily occurrence lasting till September when the monsoons gradually begin retreating southward to the southern part of Nigeria. Rainfall totals in central Nigeria varies from 1,100 mm ( 43.3 in ) in the lowlands of the river Niger Benue trough to over 2,000 mm ( 78.7 in ) along the south western escarpment of the Jos Plateau .
  Fact 0.0: The Intertropical Convergence Zone (ITCZ) swings northward over West Africa from the Southern Hemisphere in April.
  Fact 0.1: In April, heavy showers come from pre-monsoonal convective clouds, mainly in the form of squall lines.
  Fact 0.2: The squall lines are also known as the north easterlies.
  Fact 0.3: The north easterlies formed mainly as a result of the interactions of the two dominant airmasses in Nigeria.
  Fact 0.4: The two dominant airmasses in Nigeria are the Maritime tropical (south westerlies) and the Continental tropical (north easterlies).
  Fact 0.5: The pre-monsoonal showers begin in central Nigeria.
  Fact 0.6: The monsoons from the South Atlantic Ocean arrive in central Nigeria in July.
  Fact 0.7: The monsoons bring high humidity, heavy cloud cover and heavy rainfall to central Nigeria in July.
  Fact 0.8: The rainfall from the monsoons can be a daily occurrence in central Nigeria.
  Fact 0.9: The monsoon rainfall in central Nigeria lasts until September.
  Fact 0.10: The monsoons gradually begin retreating southward to the southern part of Nigeria when September arrives.
  Fact 0.11: Rainfall totals in central Nigeria vary from 1,100 mm (43.3 in) in the lowlands of the river Niger Benue trough.
  Fact 0.12: Rainfall totals in central Nigeria reach over 2,000 mm (78.7 in) along the south western escarpment of the Jos Plateau.

Retrieved items:
<item 1>
Geography of Nigeria
These are the dry season and the rainy season . The dry season is accompanied by a dust laden airmass from the Sahara Desert , locally known as Harmattan , or
by its main name , The Tropical Continental ( CT ) airmass , while the rainy season is heavily influenced by an airmass originating from the south atlantic
ocean , locally known as the south west wind , or by its main name , The Tropical Maritime ( MT ) airmass . These two major wind systems in Nigeria are known as
the trade winds . Trade winds ( edit ) Tropical Maritime airmass ( edit ) The tropical maritime airmass ( MT ) is responsible for Nigeria 's rainy season . This
wind ( the tropical maritime airmass ) invades the country from February in the southern part of Nigeria while it takes longer for the wind to fully cover the
whole of the country , reaching the northern part of Nigeria in June . Its invasion is as a result of the northward retreat , of the tropical continental
airmass ( CT ) known as the harmattan .
</item 1>

<item 2>
Geography of Nigeria
With the Intertropical Convergence Zone ( ITCZ ) swinging northward over West Africa from the Southern Hemisphere in April , heavy showers coming from
pre-monsoonal convective clouds mainly in the form of squall lines also known as the north easterlies formed mainly as a result of the interactions of the two
dominant airmasses in Nigeria known as the Maritime tropical ( south westerlies ) and the Continental tropical ( north easterlies ) , begins in central Nigeria
while the Monsoons from the south atlantic ocean arrives in central Nigeria in July bringing with it high humidity , heavy cloud cover and heavy rainfall which
can be daily occurrence lasting till September when the monsoons gradually begin retreating southward to the southern part of Nigeria. Rainfall totals in
central Nigeria varies from 1,100 mm ( 43.3 in ) in the lowlands of the river Niger Benue trough to over 2,000 mm ( 78.7 in ) along the south western escarpment
of the Jos Plateau . The Sahel climate or tropical dry climate , is the predominant climate type in the northern part of Nigeria . Annual rainfall totals are
lower compared to the southern and central part of Nigeria .
</item 2>

<item 3>
Geography of Nigeria
The Tropical continental airmass ( CT ) loses its strength as a major airmass in the region of west Africa and over Nigeria at this time ( around February in
the southern part of Nigeria to June in northern Nigeria ) and begins to retreat coupled with the rising of air in form of convection within this airmass (
Tropical continental airmass ( CT ) ) , further weakening the dominance of the wind over west Africa and Nigeria . The Tropical continental airmass ( CT )
finally retreats from most part of Nigeria , and the West African atmosphere around April to May , leaving an empty atmosphere over Nigeria . The sun 's rays
enters into the atmosphere of Nigeria more intense than it does during the presence of the Tropical continental airmass , which contained dust ( in form of haze
) that reduced the intensity of the sun . The overheating of the west Africa land mass and Nigeria in particular creates a low pressure region over west Africa
and Nigeria . This low pressure zone attracts the Tropical Maritime Airmass ( MT ) from the south Atlantic Ocean since areas of low pressures experiences inward
blowing winds because winds are moving air blowing outwards from regions of high pressure to regions of low pressure .
</item 3>

<item 4>
Geography of Nigeria
The Tropical Maritime Airmass is a warm humid and unstable trade wind due to its warmth . Convectional currents are easily set up within the airmass whenever
there is little instability in the airmass as a result of a slight to a very high orographic uplift in mountainous regions like the obudu plateau or the heating
of the land which can trigger the formation of cumulonimbus cloud leading to thunderstorms within the airmass . During the dominance of the Tropical Maritime
Airmass ( MT ) in the rainy season of Nigeria , mornings are bright and sunny , the sun 's heating of the land in the mornings and afternoons sets up
convectional currents , these currents rise vertically and cumulonimbus clouds are formed , by afternoons to evenings , torrential downpour follows . The
Easterly wave or the African easterly waves is another major contributor of rainfall during the summer monsoons months of May to September in Nigeria . The
nature of this waves changes at about the 15 degrees line . The waves that pass south of this line carry moisture and create convection that leads to rain
clouds .
</item 4>

<item 5>
Geography of Nigeria
The northward retreat of the tropical continental airmass ( CT ) , is caused by the sun 's northward shift from the tropic of capricorn in the southern
hemisphere to the tropic of cancer in the northern hemisphere . This shift begins from February and ends in June , when the sun is fully overhead , at the
tropic of cancer in the northern hemisphere . During this northward migration of the sun as a result of the earth tilting along its axis , the sun crosses the
equator ( around March ) , moving over west Africa at this time on its journey to the northern hemisphere . West Africa comes directly under the sun at this
time . The sun is overhead throughout west Africa and over Nigeria during this period of the sun 's northward migration to the tropic of cancer in the northern
hemisphere . The whole of West Africa is heated intensely as result of the increased insolation received from the sun being overhead over west Africa .
Temperatures can climb as high as 35 ° C ( 95.0 ° F ) over west Africa during this time .
</item 5>

<item 6>
Geography of Nigeria
In the rainy season it is damp , and the rainfalls are usually abundant . The dry season of Nigeria is a period of little cloud cover in the southern part of
Nigeria to virtually no cloud cover in the northern part of Nigeria . The sun shines through the atmosphere with little obstructions from the clear skies making
the dry season in Nigeria a period of warm weather conditions.In the middle of the dry season around December , a dusty wind from the Sahara Desert called the
harmattan enters Nigeria from the northeastern part of the country blocking sun rays partially from shining and also creating haze in the atmosphere , this
activities of the wind lowers temperatures considerably saving inhabitants for sometime , from the scorching heat that would have occurred as a result of
clearer skies during the dry season . But with the withdrawal of this wind around March to April following the onset of the rainy season , temperatures can go
as high as 44 ° C ( 111.2 ° F ) in some parts of Nigeria . Semi temperate weather conditions prevail on the highlands in central Nigeria above 1,200 metres (
3,937 ft ) above sea level , namely the Jos Plateau .
</item 6>

<item 7>
Geography of Nigeria
This climate , the tropical savanna climate exhibits a well marked rainy season and a dry season with a single peak known as the summer maximum due to its
distance from the equator . Temperatures are above 18 ° C ( 64 ° F ) throughout the year . Abuja , Nigeria 's capital city found in central Nigeria , has a
temperature range of 18.45 ° C ( 65.21 ° F ) to 36.9 ° C ( 98.4 ° F ) , and an annual rainfall of about 1,500 mm ( 59.1 in ) with a single rainfall maxima in
September . The single Dry season experienced in this climate , the tropical savanna climate in central Nigeria beginning from December to march , is hot and
dry with the Harmattan wind , a continental tropical ( CT ) airmass laden with dust from the Sahara Desert prevailing throughout this period .
</item 7>

<item 8>
Trade winds are persistent tropical easterlies: northeasterly in the Northern Hemisphere and southeasterly in the Southern Hemisphere. Driven by Hadley-cell
circulation and the Coriolis effect, they converge near the equator and are strongest in winter; weaker winds can bring more tropical rainfall. They steer
tropical storms, shape cloud formation, and carry Saharan dust across the Atlantic. For centuries, sailors used them to cross oceans, helping establish European
trade routes and expansion.
</item 8>

<item 9>
Geography of Nigeria
The rest of the southeast receives between 2,000 and 3,000 mm ( 118.1 in ) of rain per year . The southern region of Nigeria experiences a double rainfall
maxima characterised by two high rainfall peaks , with a short dry season and a longer dry season falling between and after each peaks . The first rainy season
begins around March and last to the end of July with a peak in June , this rainy season is followed by a short dry break in August known as the August break
which is a short dry season lasting for two to three weeks in August . This break is broken by the short rainy season starting around early September and
lasting to Mid October with a peak period at the end of September . The ending of the short rainy season in October is followed by long dry season . This period
starts from late October and lasts till early March with peak dry conditions between early December and late February . The tropical savanna climate or tropical
wet and dry climate , is extensive in area and covers most of Western Nigeria to central Nigeria beginning from the Tropical rainforest climate boundary in
southern Nigeria to the central part of Nigeria , where it exerts enormous influence on the region .
</item 9>

<item 10>
Geography of Nigeria
Terrestrial Ecoregions . World Wildlife Fund . Jump up ^
http://sunday.dailytrust.com/index.php?option=com_content&view=article&id=3565:maiduguri-residents-how-we-cope-under-harsh-48-degree-celsius&catid=41:latest-news&Itemid=26
Archived 2011 - 08 - 30 at the Wayback Machine . Jump up ^ http://desertification.wordpress.com/2010/03/25/late-dust-storm-covers-nigeria-google-ap/ Jump up ^
College Park MD ( SPX ) ( Jun 11 , 2004 ) . `` EARTH OBSERVATION Researchers Seeing Double On African Monsoons '' . SPACE MEDIA NETWORK PROMOTIONS . Retrieved
27 May 2011 . Jump up ^ `` About the Country Nigeria '' . CANUK. 2011 . Archived from the original on 16 March 2011 . Retrieved 27 May 2011 . Jump up ^
http://www.nigeria-weather.com/ ^ Jump up to : `` Nigeria '' . Encarta . Microsoft .
</item 10>

<item 11>
Geography of Nigeria
Geography of Nigeria - wikipedia Geography of Nigeria Jump to : navigation , search Location of Nigeria Nigeria map of Köppen climate classification . Satellite
image of Nigeria Nigeria is a country in West Africa . Nigeria shares land borders with the Republic of Benin in the west , Chad and Cameroon in the east , and
Niger in the north . Its coast lies on the Gulf of Guinea in the south and it borders Lake Chad to the northeast . Noted geographical features in Nigeria
include the Adamawa highlands , Mambilla Plateau , Jos Plateau , Obudu Plateau , the Niger River , River Benue and Niger Delta . Nigeria is found in the Tropics
, where the climate is seasonally damp and very humid . Nigeria is affected by four climate types ; these climate types are distinguishable , as one moves from
the southern part of Nigeria to the northern part of Nigeria through Nigeria 's middle belt . Contents ( hide ) 1 Climate types found in Nigeria 2 Seasons 3
Trade winds 3.1 Tropical maritime airmass 3.2 Tropical continental airmass 3.2.
</item 11>

<item 12>
Geography of Nigeria
Temperatures in the northern part of Nigeria can go as high as 48 ° C ( 118.4 ° F ) in cities like Maiduguri . The high temperatures coupled with an increase in
insolation causes a region of low pressure to develop over west Africa and Nigeria ( between March to May ) . The Tropical continental airmass ( CT ) from the
Sahara Desert in the northern part of West Africa , is weakened due to the overheating of the land surface in west Africa and Nigeria at this time . The
Tropical continental airmass ( CT ) begins to retreat northwards to the Sahara Desert due to massive heating of the land which transfers heat in the form of
convection into the Tropical continental airmass ( CT ) which constitutes the main layer of air above the land . This transfer of heat in the Tropical
continental airmass ( CT ) in turn , causes the wind to expand and become lighter as this is the normal behaviour for winds moving above intensely heated
grounds .
</item 12>

<item 13>
Geography of Nigeria
Nigeria 's northern end is south of the 15 degrees line at about 14 degrees . Nigeria 's location in the wetter part of the easterly waves south of the 15
degree line creates wetter climatic conditions for Nigeria especially during the monsoons . Tropical continental airmass ( edit ) The Tropical Continental
Airmass ( CT ) locally known as the harmattan , is a wind originating from North Africa which crosses the Sahara Desert into west Africa to Nigeria . This
airmass dominates Nigeria 's climate during the dry season from December to March . The Tropical continental airmass is dusty and creates a haze within the
atmosphere of west Africa and Nigeria when it predominates . The haze is as a result of the dust within the airmass limiting visibility and blocking much of the
sun 's rays from reaching the earth . Effects of the tropical continental airmass ( edit ) The mass has no ability of forming rain due to low humidity within
the airmass , since it crosses the Sahara Desert , it picks up dust instead of water thereby creating little chances for rainfall .
</item 13>

<item 14>
Geography of Nigeria
The airmass makes life difficult as a result of low visibility which hampers transportation . The dust haze creates an almost desert conditions in the country
during the dominance of the Tropical continental airmass ( the harmattan ) . But its coming brings some relief to farmers since the low humidity present in the
air quickens the drying of their crops . Temperature ( edit ) Nigeria 's location in the tropics has given her a tropical hot climate . Temperatures in Nigeria
vary according to the seasons of the year as with other lands found in the tropics . Nigeria 's seasons are determined by rainfall with rainy season and dry
season being the major seasons in Nigeria . The rainy season of Nigeria brings in cooler weather to the country as a result of an increased cloud cover that
acts as a blockage to the intense sunshine of the tropics by blocking much of the suns rays in the rainy season ; this in turn cools the land , and the winds
above the ground remains cool thereby making for cooler temperatures during the rainy season . But afternoons in the rainy season can be hot and humid , a
feature of tropical climates .
</item 14>

<item 15>
Geography of Nigeria
Annual rainfall totals are lower compared to the southern and central part of Nigeria . The rainy season in the northern part of Nigeria last for only three to
four months ( June -- September ) . The rest of the year is hot and dry with temperatures climbing as high as 40 ° C ( 104.0 ° F ) . Alpine climate or highland
climate or mountain climate are found on highlands regions in Nigeria . Highlands with the alpine climate in Nigeria , are well over 1,520 metres ( 4,987 ft )
above sea level . Due to their location in the tropics , this elevation is high enough to reach the temperate climate line in the tropics thereby giving the
highlands , mountains and the plateau regions standing above this height , a cool mountain climate . Seasons ( edit ) Nigeria , like the rest of West Africa and
other tropical lands , has only two seasons . These are the dry season and the rainy season .
</item 15>

<item 16>
Geography of Nigeria
The Tropical monsoon climate has a very small temperature range . Then temperature ranges are almost constant throughout the year , for example , Warri town in
the southern part of Nigeria , records a maximum of 28 ° C ( 82.4 ° F ) for its hottest month while its lowest temperature is 26 ° C ( 78.8 ° F ) in its coldest
month . The temperature difference of Warri town is not more than 2 ° C ( 5 ° F ) . The southern part of Nigeria experiences heavy and abundant rainfall . These
storms are usually convectional in nature due to the regions proximity , to the equatorial belt . The annual rainfall received in this region is very high ,
usually above the 2,000 mm ( 78.7 in ) rainfall totals giving for tropical rainforest climates worldwide . Over 4,000 mm ( 157.5 in ) of rainfall is received in
the coastal region of Nigeria around the Niger delta area . Bonny town found in the coastal region of the Niger delta area in southern Nigeria receives well
over 4,000 mm ( 157.5 in ) of rainfall annually .
</item 16>

<item 17>
Geography of Nigeria
Southernmost point -- unnamed headland south of the town of Egeregere , Bayelsa State . Westernmost point -- unnamed location on the border with Benin Republic
immediately east of the Beninoise town of Jabata , Oyo State . References ( edit ) Jump up ^ http://www.britannica.com/EBchecked/topic/390302/monsoon Jump up ^
`` Archived copy '' . Archived from the original on 2011 - 05 - 11 . Retrieved 2011 - 05 - 27 . Jump up ^ http://iahs.info/redbooks/a281/iahs_281_277.pdf Jump
up ^ Adedoyin J.A. ( 1989 ) . `` Initiation of West African squall lines '' . Meteorology and Atmospheric Physics. 41 : 99 -- 103 . doi : 10.1007 / BF01043455 .
Jump up ^ `` Jos Plateau forest - grassland mosaic '' . Terrestrial Ecoregions . World Wildlife Fund .
</item 17>

<item 18>
Nigeria, in tropical West Africa, borders Benin, Niger, Chad and Cameroon, with a southern coast on the Gulf of Guinea and Lake Chad to the northeast. Major
features include the Niger and Benue valleys, highlands and plateaus, and the vast Niger Delta. Climate ranges from humid, exceptionally rainy southern monsoon
to central savanna and dry northern Sahel; highlands are cooler. The country has rainy and dry seasons, with Harmattan dust winds in the dry season.
</item 18>

<item 19>
Geography of Nigeria
North of this is fresh water swamp , containing different vegetation from the salt water mangrove swamps , and north of that is rain forest . The savannah zone
's three categories are divided into mm ' Guinean forest - savanna mosaic , made up of plains of tall grass which are interrupted by trees , the most common
across the country ; Sudan savannah , similar but with shorter grasses and shorter trees ; and Sahel savannah patches of grass and sand , found in the northeast
. Natural resources and land Use ( edit ) Nigeria 's natural resources include but are not limited to petroleum ( see petroleum in Nigeria ) , tin , columbite ,
iron ore , coal , limestone , lead , zinc , natural gas , hydropower , and arable land . Extreme points ( edit ) This is a list of the extreme points of Nigeria
, the points that are farther north , south , east or west than any other location . Northernmost point -- unnamed location on the border with Niger immediately
northwest of the town of Chadawa , Sokoto State . Easternmost point -- unnamed location on the border with Cameroon immediately east of the village of Munyego ,
Borno State .
</item 19>

<item 20>
Geography of Nigeria
Annual rainfall totals vary from 2400 to over 4000 millimeters . Niger Delta cities and their annually rainfall totals in millimeters : Warri -- 2,730 mm
Forcados ( coastal town in the Niger Delta ) -- 4,870 mm Port Harcourt -- 2,400 mm Calabar ( coastal city ) -- 3,070 mm ( rainiest city with over one million
people in Nigeria ) Bonny ( south of Port Harcourt ) -- 4,200 mm Vegetation ( edit ) Vegetation map of Nigeria . Nigeria is covered by three types of vegetation
: forests ( where there is significant tree cover ) , savannahs ( insignificant tree cover , with grasses and flowers located between trees ) , and montane land
. ( The latter is the least common , and is mainly found in the mountains near the Cameroon border . ) Both the forest zone and the savannah zone are divided
into three parts . Some of the forest zone 's most southerly portion , especially around the Niger River and Cross River deltas , is mangrove swamp ( see
Central African mangroves ) .
</item 20>
=== END ITEM id=64c9a76a877cd54c ===
