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

=== ITEM id=b43fad3bf0eeec2c ===
Gold sentences and facts:
Sentence 0: The new season of The Little Couple premiered on September 19 , 2017 .
  Fact 0.0: A new season of The Little Couple premiered on September 19, 2017.

Retrieved items:
<item 1>
The Little Couple
The couple has tests to determine if they can have a baby . 35 `` There 's an Art to It '' June 15 , 2010 ( 2010 - 06 - 15 ) N / A The couple celebrates their
second wedding anniversary . In honor of being together for two years , Bill gives Jen two of everything , including flowers and cards . 36 `` Runway Dreams ''
June 22 , 2010 ( 2010 - 06 - 22 ) N / A The couple goes to their first fashion show , which features spring dresses celebrity designer , Chloe Dao . Chloe also
surprises Jen by showing how she will make a dress for her . 5 37 `` Spotlight on Jen '' June 29 , 2010 ( 2010 - 06 - 29 ) N / A Jen is asked to speak at a
pediatric conference in Atlanta . Jen gets to show off her custom - made gown at the gala reception . 6 38 `` It 's Comedy Tonight ! ''
</item 1>

<item 2>
The Little Couple
15 125 `` Jen 's Big 4 - 0 '' June 10 , 2014 ( 2014 - 06 - 10 ) 2.90 Jen gets ready to turn 40 and thinks the family are going to the beach in Galveston , Texas
, but Bill has a surprise in store for her milestone birthday . 16 126 `` I Do ... Again '' June 17 , 2014 ( 2014 - 06 - 17 ) 3.06 Bill reveals the vow renewal
he has been planning and high winds put the ceremony in jeopardy . Season 7 ( 2014 -- 15 ) ( edit ) No. in season No. in series Title Original air date U.S.
viewers ( million ) 127 `` Have a Little Faith '' December 2 , 2014 ( 2014 - 12 - 02 ) 2.61 Will and Zoey are baptized in Florida . Later , the family takes a
trip to Washington , D.C.
</item 2>

<item 3>
The Little Couple
The Little Couple - wikipedia The Little Couple Jump to : navigation , search The Little Couple Genre Reality Starring Bill Klein Jennifer Arnold - Klein
William Rijin Klein Zoey Nidhi Klein Country of origin United States Original language ( s ) English No. of seasons 8 No. of episodes 134 Production Executive
producer ( s ) Eric Schotz Ruth Rivin Melissa Tallerine Producer ( s ) Elizabeth Massie Oliver Oertel Sonya Gay Bourn Editor ( s ) Adrian Herrera Paul Yates
Ryan Ely Scott Reynolds Camera setup Multiple Running time 22 to 24 minutes Production company ( s ) LMNO Productions Release Original network TLC Picture
format 480i ( SDTV ) 1080i ( HDTV ) Original release May 26 , 2009 ( 2009 - 05 - 26 ) -- present External links Website www.thelittlecouple.net The Little
Couple is an American reality television series on TLC that debuted May 26 , 2009 . The series features Bill Klein , a businessman , and Dr. Jennifer Arnold , a
neonatologist , who both have skeletal dysplasia .
</item 3>

<item 4>
The Little Couple
9 135 `` New Challenges '' March 1 , 2016 ( 2016 - 03 - 01 ) N / A Jen and Bill have a night out just for adults at a local escape room . Meanwhile , Zoey has
her first Indian dance lesson ; and the family attends a Chinese lantern festival in Houston . 10 136 `` A Little 4 - 1 - 1 '' March 8 , 2016 ( 2016 - 03 - 08 )
N / A Bill and Jen answer questions and go over topics like parenting , issues from being little people , and having their own television show . References (
edit ) Jump up ^ `` TLC Heats Up Summer Schedule with New Premieres '' . The Futon Critic. April 27 , 2009 . Retrieved April 19 , 2013 . Jump up ^ Srikameswaran
, Anita ( August 7 , 2001 ) . `` Meet Dr. Arnold '' . Post-Gazette . Retrieved August 6 , 2013 . Jump up ^ George , Cindy ( May 24 , 2009 ) .
</item 4>

<item 5>
The Little Couple
10 61 `` Another Egg - Cellent Attempt '' July 12 , 2011 ( 2011 - 07 - 12 ) 1.12 After a long day in the NICU , Jen and Bill are off to Los Angeles for another
attempt at extracting eggs . 11 62 `` Big Apple Anniversary '' July 19 , 2011 ( 2011 - 07 - 19 ) 1.08 Jen and Bill are celebrating their third anniversary in
New York City 12 63 `` New House Delays '' July 26 , 2011 ( 2011 - 07 - 26 ) 1.07 There are several weeks before Jen and Bill can move into their new house . 13
64 `` The Match Game '' August 2 , 2011 ( 2011 - 08 - 02 ) 1.20 Bill and Jen are asked to speak to kids about bullying at a local school . It 's time for Bill
and Jen to meet their potential surrogate face - to - face . 14 65 `` Will You Be My Surrogate ? ''
</item 5>

<item 6>
The Little Couple
6 81 `` A Store is Born '' April 3 , 2012 ( 2012 - 04 - 03 ) 0.82 Bill needs to renovate his new pet store and hire employees . Judy helps Bill interview
potential employees and Jen gives her opinion on the design . 7 82 `` A Very Klein Christmas '' April 10 , 2012 ( 2012 - 04 - 10 ) 0.87 Bill and Jen are having
a big holiday celebration with both their families in their new house . 8 83 `` Ready , Set , Relax ! '' April 10 , 2012 ( 2012 - 04 - 10 ) 0.84 Between their
recent surrogacy attempt and the busy holidays , life has become very stressful for Bill and Jen . Bill takes Jen to Galveston for a surprise weekend at the
beach . 9 84 `` Grand Opening Weekend '' April 17 , 2012 ( 2012 - 04 - 17 ) 0.68 It 's Grand Opening Weekend for Bill 's new pet store . Jen finds out she needs
to get to Los Angeles for an egg extraction during the celebration .
</item 6>

<item 7>
The Little Couple
2012 ) Anderson ( March 20 , 2012 ) Episodes ( edit ) Season Episodes Originally aired First aired Last aired 14 May 26 , 2009 August 4 , 2009 18 October 27 ,
2009 February 23 , 2010 19 June 1 , 2010 December 7 , 2010 24 May 31 , 2011 November 1 , 2011 5 35 March 20 , 2012 October 15 , 2013 6 16 March 4 , 2014 June 17
, 2014 7 12 December 2 , 2014 June 30 , 2015 8 10 January 5 , 2016 March 8 , 2016 Season 1 ( 2009 ) ( edit ) No. in series No. in season Title Original air date
0 0 `` Little People : Just Married '' January 19 , 2009 ( 2009 - 01 - 19 ) Bill Klein and Jennifer Arnold are introduced in this one - hour special following
them before , during , and after their wedding .
</item 7>

<item 8>
The Little Couple
in season No. in series Title Original air date U.S. viewers ( millions ) 111 `` Zoey Makes 4 '' March 4 , 2014 ( 2014 - 03 - 04 ) 3.89 Jen and Bill go on a
trip to India to pick up their adopted daughter , Zoey , but they wonder how Will will react upon meeting his new baby sister . 112 `` The Unexpected '' March
11 , 2014 ( 2014 - 03 - 11 ) 3.16 Jen begins to feel ill on the way to New Delhi while she and Bill are in India to pick up their daughter , Zoey . She must
make a difficult decision in which she has to leave New Delhi and return to the U.S , affecting the whole family . 113 `` We 're in This Together '' March 18 ,
2014 ( 2014 - 03 - 18 ) 3.21 Jen finds out she has cancer and must go through treatment . Afterwards , the family decorates for Christmas .
</item 8>

<item 9>
The Little Couple
33 108 `` Time Out for Will '' October 1 , 2013 ( 2013 - 10 - 01 ) 2.07 The couple receives promising news from India about their pending adoption ; Jen wants
to get in more bonding time with Will before they add to their family . 34 109 `` Making a Splash '' October 8 , 2013 ( 2013 - 10 - 08 ) 2.01 Will navigates his
new home with confidence ; with the hazards of a pool Bill and Jen decide its time for him to learn to swim . 35 110 `` Countdown to India '' October 15 , 2013
( 2013 - 10 - 15 ) 2.19 Bill and Jen prepare for the trip to India to adopt their daughter , Zoey . Season 6 ( 2014 ) ( edit ) No. in season No. in series Title
Original air date U.S.
</item 9>

<item 10>
The Little Couple
12 138 `` A Little Q&A '' June 30 , 2015 ( 2015 - 06 - 30 ) 1.44 Jen and Bill answer questions from their fans about their lives and feelings . Season 8 ( 2016
) ( edit ) No. in season No. in series Title Original air date U.S. viewers ( million ) 127 `` Zoey 's 4th Birthday '' January 5 , 2016 ( 2016 - 01 - 05 ) 2.61
In the Season 10 premiere , Zoey 's about to turn 4 , and Jen decides on a princess tea party theme for her celebration , but Bill worries that her planning is
a bit over the top . 128 `` Back to School '' January 12 , 2016 ( 2016 - 01 - 12 ) 2.09 The kids get haircuts as the new school year approaches . Also : Bill
takes Will grocery shopping for his lunches ; and Jen and Zoey go for a mani - pedi . 129 `` Safety First ! ''
</item 10>

<item 11>
The Little Couple
14 65 `` Will You Be My Surrogate ? '' September 27 , 2011 ( 2011 - 09 - 27 ) 1.31 The Little Couple meet Cindy and James , the couple that may be their
surrogate family . 15 66 `` See You Later , Alligator ? '' September 27 , 2011 ( 2011 - 09 - 27 ) 1.01 While Bill goes camping , Jen works with a local interior
designer . 16 67 `` Uncle Bill '' October 4 , 2011 ( 2011 - 10 - 04 ) 1.09 The couple heads to Florida to meet the newest member of the Klein family . The baby
reinforces Bill and Jen 's desire that they are ready to become parents . 17 68 `` Mother Knows Best '' October 4 , 2011 ( 2011 - 10 - 04 ) 1.04 Jen 's mom is
in town to help the couple pack up their rental house . The interior designer shows them his design plans for the new house .
</item 11>

<item 12>
The Little Couple
Arnold is a neonatologist who works at the Texas Children 's Hospital , and Klein is a medical supplies and telemarketing businessman . They were originally
introduced in a one - hour TLC special , Little People : Just Married . Season 1 of the show premiered on May 26 , 2009 . Season 2 premiered on October 27 ,
2009 . On February 22 , 2010 , TLC renewed The Little Couple for a third season consisting of 20 episodes . The mid-season finale aired after 9 episodes on July
27 , 2010 , and season 3 returned on October 12 , 2010 . It was announced on Facebook that the show would be returning for its 4th season on May 31 , 2011 .
Again , the season was split , with the second half of season 4 premiering on September 27 , 2011 . In February 2012 , Klein opened Rocky&Maggie in Rice Village
Houston . named after their pets Chihuahua Rocky and rescue mutt terrier Maggie . Arnold 's mother Judy manages the store .
</item 12>

<item 13>
The Little Couple
`` ' The Little Couple ' Season 6 to Premiere Tuesday , March 4 on TLC '' . TV by the Numbers ( Press release ) . Retrieved February 5 , 2014 . Jump up ^ ``
Tuesday 's Cable Ratings : 10 - 19 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday 's Cable Ratings : 10 - 26 - 10 '' . The Futon Critic . Jump up ^ ``
Tuesday 's Cable Ratings : 11 - 2 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday 's Cable Ratings : 11 - 9 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday
's Cable Ratings : 11 - 23 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday 's Cable Ratings : 11 - 30 - 10 '' . The Futon Critic . ^ Jump up to : `` Tuesday
's Cable Ratings : 5 - 31 - 11 '' . The Futon Critic .
</item 13>

<item 14>
The Little Couple
Jen makes an emotional visit to a patient undergoing chemotherapy . 18 32 `` Before We Build , We Rent '' February 23 , 2010 ( 2010 - 02 - 23 ) Things get crazy
when Jen and Bill move into their temporary rental . Bill loses the watch that Jen gave him on their anniversary . Rocky sneaks under the fence of the new
backyard . Season 3 ( 2010 ) ( edit ) No. in series No. in season Title Original air date U.S. viewers ( millions ) 33 `` Breaking New Ground '' June 1 , 2010 (
2010 - 06 - 01 ) N / A Bill and Jen each get a new look for summer . The couple must choose windows and plumbing fixtures for their new home . 34 `` Testing ,
Testing '' June 8 , 2010 ( 2010 - 06 - 08 ) N / A Miguel pours the foundation for Jen and Bill 's future home . The couple has tests to determine if they can
have a baby .
</item 14>

<item 15>
The Little Couple
The new season of The Little Couple premiered on September 19 , 2017 . Television appearances ( edit ) The Oprah Winfrey Show ( March 9 , 2009 ) The Today Show
( July 7 , 2009 ) The Dr. Oz Show ( October 1 , 2009 ) Good Day L.A. ( December 16 , 2009 ) The Wendy Williams Show ( May 25 , 2010 ) ABC News ( May 25 , 2010 )
KHOU Great Day Houston ( August 19 , 2010 ) The Doctors ( 2008 TV series ) ( October 6 , 2010 ) ABC 13 ( November 18 , 2010 ) Good Day L.A. ( August 2 , 2011 )
KHOU : Great Day Houston ( August 2 , 2011 ) Extreme Makeover : Home Edition ( October 16 , 2011 ) KHOU : Great Day Houston ( November 23 , 2011 ) KHOU : Great
Day Houston ( February 2 , 2012 ) Fox News ( March 19 , 2012 ) Anderson ( March 20 ,
</item 15>

<item 16>
The Little Couple
10 42 `` New House , New Hormones ! '' October 12 , 2010 ( 2010 - 10 - 12 ) N / A Jen and Bill check up on the construction of their new home . And later on ,
it 's time for Jen 's first fertility medication . 11 43 `` Cruisin ' to the Caribbean '' October 12 , 2010 ( 2010 - 10 - 12 ) N / A Bill , Jen , and the entire
family are invited by Bill 's brother to go on a cruise to the Bahamas . 12 44 `` We Have a Project '' October 19 , 2010 ( 2010 - 10 - 19 ) 1.14 Jen 's parents
consider moving to Houston with the prospect of Jen and Bill giving them a grandchild . 13 45 `` Rocky 's Companion '' October 26 , 2010 ( 2010 - 10 - 26 ) 1.15
Jen 's hip pain keeps her from helping on chore day . Also , Bill steps up while Jen scopes out dog adoption sites online . 14 46 `` What 's Up Doctors ? ''
</item 16>

<item 17>
The Little Couple
Jump up ^ George , Cindy ( May 24 , 2009 ) . `` Houston doc 's tale to be featured in TV 's Little Couple '' . The Houston Chronicle . Retrieved August 6 , 2013
. Jump up ^ O'Hare , Kate ( June 18 , 2009 ) . `` ' The Little Couple ' takes on the world '' . The Sudbury Star . Retrieved August 6 , 2013 . Jump up ^ Gorman
, Bill ( February 22 , 2010 ) . `` The Little Couple Renewed For Third Season By TLC '' . TV by the Numbers .
</item 17>

<item 18>
The Little Couple
22 73 `` The Start of Something Big '' October 25 , 2011 ( 2011 - 10 - 25 ) 1.12 Bill and Jen ' must decide if they are willing to have their two embryos go
through genetic testing . 23 74 `` A Little More Q & A '' October 25 , 2011 ( 2011 - 10 - 25 ) 1.14 Bill and Jen take viewer questions and an inside view of the
past four seasons . 24 75 `` Are We Pregnant ? '' November 1 , 2011 ( 2011 - 11 - 01 ) 1.50 Bill and Jen 's embryos have thawed and now it 's time to transfer
them to their surrogate . Season 5 ( 2012 -- 13 ) ( edit ) No. in series No. in season Title Original air date U.S. viewers ( millions ) 76 `` Getting Back on
Track '' March 20 , 2012 ( 2012 - 03 - 20 ) 1.11 Bill and Jen are ready to move forward following their surrogate 's miscarriage .
</item 18>

<item 19>
The Little Couple
18 50 `` Pushing the House Forward '' November 30 , 2010 ( 2010 - 11 - 30 ) 1.59 Jen is needed on a case at the hospital leaving Bill to communicate her visions
for the look of the house . 19 51 `` This Changes Everything '' December 7 , 2010 ( 2010 - 12 - 07 ) N / A A big week for the couple ; Bill 's parents are in
town , and a big conversation with Dr. Boostanfar is on the horizon . The couple learn that Jen 's hormone shots are not doing as well as they first expected .
Season 4 ( 2011 ) ( edit ) No. in series No. in season Title Original air date U.S. viewers ( millions ) 52 `` Third Time 's a Charm ? '' May 31 , 2011 ( 2011 -
05 - 31 ) 1.19 The discovery of two fertile eggs leave Bill and Jen to wonder if there will be a reason to celebrate .
</item 19>

<item 20>
The Little Couple
Arnold 's mother Judy manages the store . Season 5 began on March 20 , 2012 , and follows Klein and Arnold as they move into their custom - built dream home and
launch a brand - new business . In March 2013 , they adopted their son , Will , from Hohhot , China . The adoption of their son , who also has dwarfism , is
featured in Season 5 . On October 15 , 2013 , they adopted a daughter , Zoey , also a little person , from Delhi , India . The series went into an hiatus on
June 4 , 2013 , and returned on August 13 , 2013 . In December 2013 , Arnold revealed that she was diagnosed with a rare form of cancer , stage 4
choriocarcinoma , due to a non-viable pregnancy she had suffered in September 2013 . She allowed the cameras to document her struggle . Season 6 premiered on
March 4 , 2014 . It features Zoey 's adoption , Arnold 's cancer treatment , Will 's fourth birthday , baptisms , the holiday season , and Arnold 's 40th
birthday .
</item 20>
=== END ITEM id=b43fad3bf0eeec2c ===

=== ITEM id=8ca4f982c9b5c6df ===
Gold sentences and facts:
Sentence 0: In the middle of 1984 a Brazilian company called Prológica, which made its own versions of 8 bits US computers, brought to the Brazilian market a new equipment for its personal computer series called "CP" (shorten of Personal Computer in Portuguese).
  Fact 0.0: In the middle of 1984, a Brazilian company called Prológica brought a new equipment to the Brazilian market
  Fact 0.1: Prológica made its own versions of 8 bits US computers
  Fact 0.2: The new equipment was for Prológica's personal computer series
  Fact 0.3: The new equipment was called "CP"
  Fact 0.4: CP is short for Personal Computer in Portuguese
Sentence 1: The Atari ST is a line of home computers from Atari Corporation and the successor to the Atari 8-bit family.
  Fact 1.0: The Atari ST is a line of home computers from Atari Corporation
  Fact 1.1: The Atari ST is the successor to the Atari 8-bit family
Sentence 2:  The Atari ST is the first personal computer to come with a bitmapped color GUI, using a version of Digital Research's GEM released in February 1985.
  Fact 2.0: The Atari ST is the first personal computer to come with a bitmapped color GUI
  Fact 2.1: The Atari ST's bitmapped color GUI uses a version of Digital Research's GEM
  Fact 2.2: The version of Digital Research's GEM used by the Atari ST was released in February 1985

Retrieved items:
<item 1>
Computer Magazine
"Computer Magazine" is a free publication (in addition to their webcasts and other resources) sponsored by the nonprofit UTCP (United Technology and Computing
Professionals) organization, and as such charges no fees for the publication nor is influenced by advertising, so their reviews are relied on in the industry
and considered unbiased and thorough.

 "Computer Magazine" is one of the early large technology publications and resources available on the web still existent and thriving today and that has
remained independent.

 ComputerMagazine.com is a tech news and resources consolidator that publishes part of the site in a semi-time line/blogging format that is popular among their
wide following of subscriber and non-subscriber readers, allowing readers to respond and comment on various articles.

 Site contributors include many of the well known technology authors, experts and publication sources, content and articles are provided by major technology
syndicators and by external expert technology sources (such as "Computer World", "Information Week", "Network World", "Wired," "Time", etc.)
</item 1>

<item 2>
Compilers: Principles, Techniques, and Tools
Compilers: Principles, Techniques, and Tools is a computer science textbook by Alfred V. Aho, Monica S. Lam, Ravi Sethi, and Jeffrey D. Ullman about compiler
construction.

 First published in 1986, it is widely regarded as the classic definitive compiler technology text.
</item 2>

<item 3>
Megamax C
Megamax C is a K&R implementation of C for the Atari ST, Apple IIgs, and Macintosh computers.

 Sold by Megamax, Inc., based in Richardson, Texas, the package includes a one-pass compiler, linker, editor, resource construction kit, and documentation.

 In the early days of the Atari ST, Megamax C was the primary competitor to the Alcyon C compiler from Digital Research which was included in the official
developer kit from Atari.

 According to a review in "Antic" magazine, Megamax C compiled a small benchmark program six times faster than Digital Research's compiler.
</item 3>

<item 4>
Computer Magazine
Computer Magazine (and their website www.ComputerMagazine.com) is a popular magazine and online news site on computing and technology, offering current news and
reviews of popular and new business and consumer technologies, software, hardware, mobile computing, tablets, PCs, Macs, Windows, Linux, telecom, cellular,
wireless, data, cloud and science news on digital technologies and everything in the "tech-sphere and digi-verse", especially focused on information technology,
devices, software and services and related subjects, such as networking, servers, data centers and corporate data infrastructure technologies, and the Internet.

 Their online site, since 1997, is located at ComputerMagazine.com.

 "Computer Magazine" produces industry instructional and a popular ongoing webcast/podcast talk show and performs evaluations and reviews of IT industry
technology products, hardware, software and services with objective reporting widely respected as independent and objective, and trusted in the industry.
</item 4>

<item 5>
ST/Amiga Format
ST Amiga Format was a computer magazine that covered the Atari ST and Amiga computers.

 It was published by Future plc to cover the ever growing market for the, then-new, 16-bit home computers.

 Issues were equally balanced with coverage for both Commodore Amiga and Atari ST systems.

 Issue 1 included a main feature 'ST or Amiga?

 The Choice is Yours', where the pros and cons for each machine was examined.
</item 5>

<item 6>
Happy drives
Happy drives are series of disk drive enhancements for the Atari 8-bit and Atari ST computer families produced by a small company Happy Computers.

 Happy Computers is most noted for the add-in boards for the Atari 810 and Atari 1050 disk drives, which achieved a tremendous speed improvement for reading and
writing, and for the ability to "back up" floppies.

 Happy's products were among the most popular Atari computer add-ons.

 They were still in use and active in the aftermarket as of 2009.
</item 6>

<item 7>
Page 6
Page 6 (subtitled "Atari Users Magazine", and later known as New Atari User) was an independent British publication aimed at users of Atari home computers.

 It was published between 1982 and 1998.

 The computer magazine supported both the Atari 8-bit family of computers (400/800/XL/XE) and the Atari ST range.
</item 7>

<item 8>
Atari ST
The Atari ST is a line of home computers from Atari Corporation and the successor to the Atari 8-bit family.

 The initial ST model, the 520ST, saw limited release in April-June 1985 and was widely available in July.

 The Atari ST is the first personal computer to come with a bitmapped color GUI, using a version of Digital Research's GEM released in February 1985.

 The 1040ST, released in 1986, is the first personal computer to ship with a megabyte of RAM in the base configuration and also the first with a
cost-per-kilobyte of less than US$1.
</item 8>

<item 9>
PC Magazine
PC Magazine (shortened as PCMag) is an American computer magazine published by Ziff Davis.

 A print edition was published from 1982 to January 2009.

 Publication of online editions started in late 1994 and continues to this day.
</item 9>

<item 10>
ATASCII
The ATASCII character set, from ATARI Standard Code for Information Interchange", alternatively ATARI ASCII", is the variation on ASCII used in the Atari 8-bit
family of home computers.

 The first of this family were the Atari 400 and 800, released in 1979, and later models were released throughout the 1980s.

 The last computer to use the ATASCII character set was the Atari XEGS which was released in 1987.

 The Atari ST family of computers used the different Atari ST character set.
</item 10>

<item 11>
NEC SX-6
The SX-6 is a supercomputer built by NEC Corporation that debuted in 2001; the SX-6 was sold under license by Cray Inc. in the U.S. Each SX-6 single-node system
contains up to eight vector processors, which share up to 64 GB of computer memory.

 The SX-6 processor is a single chip implementation containing a vector processor unit and a scalar processor fabricated in a 0.15 μm CMOS process with copper
interconnects, whereas the SX-5 was a multi-chip implementation.
</item 11>

<item 12>
Optimus S.A.
Optimus S.A. was a Polish company specializing in assembly of PCs, fiscal systems, and providing complex IT solutions for companies.In the 1990s Optimus was one
of the leaders of the Polish computer market.
</item 12>

<item 13>
Prológica CP-400
In the middle of 1984 a Brazilian company called Prológica, which made its own versions of 8 bits US computers, brought to the Brazilian market a new equipment
for its personal computer series called "CP" (shorten of Personal Computer in Portuguese).
</item 13>

<item 14>
XaAES
FreeMint, MultiTOS, and a few more obscure OSes are all successors to TOS the proprietary operating system of the Atari ST computer.

 Later models of the ST Computer were called the TT and the Falcon.

 TOS stands for The Operating System or Tramiel Operating System, as Jack Tramiel was the owner of Atari.

 GEMDOS itself was a near clone of DOS, the IBM PC OS.

 This was most visible to users in the 8.3 character file naming system.

 Like all personal computer operating systems of the day, TOS was single tasking.

 GEM, the graphical user interface, was licensed from Digital Research and was not included in Apple's lawsuit against DR, thus the Macintosh like appearance
and ways of doing things remained on Atari computers.

 As time went on, the big goal for the ST within and without Atari was to have a multitasking TOS.
</item 14>

<item 15>
Atari Corporation
Atari Corporation was an American manufacturer of computers and video game consoles from 1984 to 1996.

 Atari Corp. was founded in July 1984 when Warner Communications sold the home computing and game console divisions of Atari, Inc. to Jack Tramiel.

 Its chief products were the Atari ST, , Atari 7800, Atari Lynx, and Atari Jaguar.

 The company reverse merged with JTS Inc. in 1996, becoming a small division, which itself closed when JTS liquidated the IP to Hasbro Interactive in 1998.
</item 15>

<item 16>
Computer Press Association
Founded in 1983, the Computer Press Association (CPA) was established to promote excellence in the field of computer journalism.

 The association was composed of working editors, writers, producers, and freelancers who covered issues related to computers and technology.

 The CPA conducted the annual Computer Press Awards, which was the preeminent editorial awards of the computer and technology media.

 The CPA Awards honored outstanding examples in print, broadcast and electronic media.

 Awards were given for print publications, such as PC Magazine; online news media, such as Newsbytes News Network (both were multiple winners); individual
columns and features by well-known journalists such as Steven Levy (author of “”); broadcast awards such as “Best Radio Program”; as well as book awards in
categories such as Best Product Specific Book.

 CPA President Jeff Yablon (1994-1996) developed an updated code of ethics for technology journalists that was adopted by many major trade show groups, most
notably Bruno Blenheim.

 The Computer Press Association disbanded in 2000.
</item 16>

<item 17>
V3 Gaming PC
V3 Gaming PC is a manufacturer of custom-built personal computers headquartered in Lomita, California.

 The company, founded in 2010 by industry veterans, touts compatibility with 3D gaming technologies such as NVIDIA 3D Vision as a selling point for its
products.

 V3 Gaming PC computers are specifically designed for the gaming and enthusiast markets, and offer different levels of performance for different usage
environments and price segments.

 V3 offers several different models of desktop computers ranging from full-tower systems to small form factor mini-PCs, all of which are liquid-cooled.

 The company also has a range of laptop computers with high-end gaming hardware and full HD displays.

 In the company's review guide, sent to technology publications along with computer samples, they state that they are developing several component-level
products, though none appear to be available at this time.
</item 17>

<item 18>
Isaac Asimov's Robot City: Odyssey
Isaac Asimov's Robot City: Odyssey is a young adult science fiction novel written in 1987 by Michael P. Kube-McDowell.

 It is part of the series Isaac Asimov's Robot City, inspired by Isaac Asimov's "Robot" series.

 The 1995 computer game Robot City is based on the plot of "Odyssey".
</item 18>

<item 19>
DTACK Grounded
DTACK Grounded was a computer hobbyist newsletter published from July 1981 to September 1985 by Hal W. Hardenberg.

 Subtitled "The Journal of Simple 68000 Systems", the newsletter was dedicated to the proposition that the Motorola 68000 CPU could be used to build simple fast
computers.

 In 1981 this was a revolutionary idea.

 This was before 68000-based personal computers like the Apple Macintosh, Commodore Amiga, and Atari ST had been created.

 In 1981 Motorola was marketing the 68000 solely as a CPU for high-end Unix workstations.

 Hal believed that the 68000 could be used as a simple embedded microprocessor as well, and used the newsletter to explain how to do that.
</item 19>

<item 20>
Volvo 440/460
The Volvo 440 and 460 are versions of a small family car produced by the Swedish manufacturer Volvo between 1987 and 1996.

 The 440 was introduced in 1987, whilst the 460 followed in 1989.

 They were built at the NedCar factory in Born, The Netherlands.

 The 440 was a five door front wheel drive hatchback and the 460 a saloon.

 They shared many components with the already successful Volvo 480, including floorpan, front and rear suspension, engines, transmission and braking systems.
</item 20>
=== END ITEM id=8ca4f982c9b5c6df ===

=== ITEM id=90577b4820db4fb3 ===
Gold sentences and facts:
Sentence 0: The 2015 Africa Magic Viewers Choice Awards (AMVCA) was held on March 7, 2015 at the Eko Hotel and Suites, Victoria Island, Lagos, Nigeria.
  Fact 0.0: The 2015 Africa Magic Viewers Choice Awards (AMVCA) was held.
  Fact 0.1: The 2015 AMVCA was held on March 7, 2015.
  Fact 0.2: The 2015 AMVCA was held at the Eko Hotel and Suites.
  Fact 0.3: The Eko Hotel and Suites is in Victoria Island, Lagos, Nigeria.
Sentence 1: Lagos initially emerged as a port city which originated on a collection of islands, which are contained in the present day Local Government Areas (LGAs) of Lagos Island, Eti-Osa, Amuwo-Odofin and Apapa; the islands are separated by creeks, fringing the southwest mouth of Lagos Lagoon, while protected from the Atlantic Ocean by barrier islands and long sand spits such as Bar Beach, which stretch up to 100 km east and west of the mouth.
  Fact 1.0: Lagos initially emerged as a port city.
  Fact 1.1: Lagos originated on a collection of islands.
  Fact 1.2: The islands are contained in the present day Local Government Areas (LGAs) of Lagos Island, Eti-Osa, Amuwo-Odofin and Apapa.
  Fact 1.3: The islands are separated by creeks.
  Fact 1.4: The creeks fringe the southwest mouth of Lagos Lagoon.
  Fact 1.5: The islands are protected from the Atlantic Ocean by barrier islands.
  Fact 1.6: The islands are protected from the Atlantic Ocean by long sand spits such as Bar Beach.
  Fact 1.7: The barrier islands and long sand spits, such as Bar Beach, stretch up to 100 km east and west of the mouth.

Retrieved items:
<item 1>
Femi Jacobs
Femi Jacobs (born Oluwafemisola Jacobs; 8 May) is a Nigerian actor, speaker and singer.

 He came into prominence for playing Makinde Esho in the film "The Meeting", which also stars Rita Dominic and Jide Kosoko.

 For his role in "The Meeting", he received a nomination for Best Actor in a Leading Role at the 9th Africa Movie Academy Awards.

 He also won the award for Best Actor in a Comedy at the 2015 Africa Magic Viewers Choice Awards (AMVCA).
</item 1>

<item 2>
British Academy Television Awards
The British Academy Television Awards, also known as the BAFTA Television Awards, are presented in an annual award show hosted by the British Academy of Film
and Television Arts (BAFTA).

 They have been awarded annually since 1955.

 It is the British equivalent to the Emmy Awards in the United States and Logie Awards in Australia.
</item 2>

<item 3>
2013 Africa Magic Viewers Choice Awards
The 2013 Africa Magic Viewers Choice Awards were held on 9 March 2014 and co-hosted by Big Brother Africa presenter IK Osakioduwa and StarGist’s host, Vimbai
Mutinhiri.

 Ivie Okujaiye and Olu Jacobs were honored with the TrailBlazer and Industry Merit Awards respectively.
</item 3>

<item 4>
The text surveys awards and broadcasters: the Soap Opera Digest Hottest Male Star award ran from 1993–1999. BAFTA Television Awards began in 1955; Best Actress
became performance-based in 1969, nominees were listed from 1970, and the category split in 2010. It notes ceremony details for 1997–2009 and 2012, plus the
separate Children’s Awards (since 1996) and BAFTA Scotland (formed 1986
</item 4>

<item 5>
Two Brides and a Baby
Two Brides and a Baby is a 2011 Nigerian romantic drama film directed by Teco Benson, starring Keira Hewatch, Kalu Ikeagwu, OC Ukeje, Chelsea Eze, Stella
Damasus-Aboderin and Okey Uzoeshi.

 It premiered on November 17, 2011.

 It received awards and nominations at Africa Movie Academy Awards, Best of Nollywood Awards and Africa Magic Viewers Choice Awards.
</item 5>

<item 6>
Essence Music Festival
The Essence Festival, known as "the party with a purpose", is an annual music festival which started in 1995 as a one-time event to celebrate the 25th
anniversary of "Essence", a magazine aimed primarily towards African-American women.

 It is the largest event celebrating African-American culture and music in the United States.

 Locally referred to as the Essence Fest, it has been held in New Orleans, Louisiana every year since 1994 except for 2006, when it was held in Houston, Texas
due to Hurricane Katrina's effect on New Orleans.

 It also held in Durban, KwaZulu-Natal in 2016.

 It features artists simultaneously performing on a main stage as well as four standing-room only superlounge stages.
</item 6>

<item 7>
British Academy Television Awards 2009
The 2009 British Academy Television Awards were held on 26 April at the Royal Festival Hall in London.

 The event was broadcast live on BBC One and was hosted by Graham Norton.

 The nominations were announced on 24 March.

 Winners in bold.
</item 7>

<item 8>
The MTV Best New Artist award began in 1984 as Best New Artist in a Video; renamed in 2007, it briefly honored an artist’s yearly work, then returned to
video-based awards and became Artist to Watch (2013–15). Actor-comedian Shaheed Woods is from Jersey City. BBC Somali leadership shifted among non-Somali
managers. Tanzanian actress Elizabeth Michael won major regional awards. The AMVCAs recognize film and TV; launched in 2013, they are
</item 8>

<item 9>
Africa Magic
Africa Magic is a collection of Pay TV entertainment channels that focus on African programming.

 "Africa Magic", which started off as single channel of the same name, is a brand owned by M-Net and now comprises eight channels.

 The first "Africa Magic" channel was launched in July 2003 as a movie channel and over the next decade, the brand expanded to include seven more channels
comprising movies, television shows and general entertainment.

 Africa Magic currently broadcasts in more than 50 African countries.

 The channels include "Africa Magic Family", "Africa Magic World", "Africa Magic Showcase", "Africa Magic Yoruba", "Africa Magic Igbo", "Africa Magic Hausa".

 "Africa Magic Epic" and "Africa Magic Urban".

 Africa Magic is also responsible for the annual Africa Magic Viewers' Choice Awards (AMVCAs), the biggest celebration of film and television talent in Africa.
</item 9>

<item 10>
OC Ukeje
Okechukwu Ukeje, known as OC Ukeje is Nigerian actor, model and musician.

 He came into prominence after winning the Amstel Malta Box Office (AMBO) reality show.

 He has received several awards including Africa Movie Academy Awards, Africa Magic Viewers Choice Awards, Nollywood Movies Awards, Best of Nollywood Awards,
Nigeria Entertainment Awards and Golden Icons Academy Movie Awards.

 He has featured in several award winning films including "Two Brides and a Baby", "Hoodrush", "Alan Poza", "Confusion Na Wa" and "Half of a Yellow Sun".
</item 10>

<item 11>
Africa Magic Viewers' Choice Awards
Africa Magic Viewers' Choice Awards (AMVCA) is an annual accolade presented by Multichoice recognizing outstanding achievement in television and film, voted on
by the general public.

 The inaugural Africa Magic Viewers’ Choice Awards ceremony was held in Lagos, Lagos State in Nigeria on 9 March 2013, and was broadcast live in more than 50
countries.

 Entries into the award ceremony are films and TV series that have been aired on Dstv Channels in the previous year.
</item 11>

<item 12>
3rd APAN Star Awards
The 3rd APAN Star Awards () is an awards ceremony for excellence in television in South Korea.

 It was held at the Hall of Jeongsimhwa International Cultural Center, Chungnam National University in Daejeon on November 15, 2014 and hosted by T-ara's Park
So-yeon and Kim Sung-joo.

 The nominees were chosen from 87 Korean dramas that aired from November 1, 2013 to September 2014.
</item 12>

<item 13>
British Academy Television Awards 1997
The 1997 British Academy Television Awards were held on 29 April at the Royal Albert Hall in London, as a joint ceremony with the British Academy Film Awards.

 To date, it is the last occasion upon which the two sets awards have been given jointly at the same event; from 1998, the Film and Television Awards were given
at separate ceremonies, for the first time since 1968.
</item 13>

<item 14>
2015 Africa Magic Viewers Choice Awards
The 2015 Africa Magic Viewers Choice Awards (AMVCA) was held on March 7, 2015 at the Eko Hotel and Suites, Victoria Island, Lagos, Nigeria.

 IK and Vimbai were the hosts of the event.

 A new category, Best Indigenous Language (Igbo), was introduced in the 2015 awards.
</item 14>

<item 15>
Eric Aghimien
Eric Enomamien Aghimien is a Nigerian director, producer, screenwriter and editor.

 His debut feature film, "A Mile from Home" won awards at both the 2014 Africa Magic Viewers Choice Awards and the 10th Africa Movie Academy Awards.
</item 15>

<item 16>
A broad reference collection profiles international actors, opera singers, filmmakers, musicians, broadcasters, chefs, comedians, and other media figures,
alongside films, TV programs, awards, and radio formats. Highlights include Ava DuVernay’s Sundance win and Oscar-nominated *Selma* and *13th*; Hou
Hsiao-hsien’s major Cannes and Venice honors; acclaimed Israeli cinema; Mira Nair’s award-winning films; and competition-honored opera singers. It
</item 16>

<item 17>
British Academy Television Awards 1998
The 1998 British Academy Television Awards were held on 18 May at the Prince of Wales Theatre in London.

 The ceremony was broadcast on ITV, hosted by Bob Monkhouse, and it was the first occasion since 1968 that the Television Awards had been held separately from
the British Academy Film Awards, instead of as a joint ceremony.
</item 17>

<item 18>
Elizabeth Michael
Elizabeth Michael (Lulu) is a Tanzanian actress.

 In 2013, she won the Zanzibar International Film Festival award for Best Actress.

 She also won 2016 Africa Magic Viewers Choice Awards for Best Movie Eastern Africa.

.

In August 2017, Africa Youth Awards named her among the 100 Most Influential Young Africans
</item 18>

<item 19>
The entries profile filmmakers Pamela B. Green, Ava DuVernay, Howard Barish, Dana Brown, Matthew O’Neill, and the Maya Deren Award; actors Emayatzy Corinealdi
and Issa Rae; musicians Emel Mathlouthi, Siti binti Saad, and Angélique Kidjo; fitness figures Ingrid Romero and Anais Zanotti; and YouTubers Lilly Singh, Wayne
Goss, and Wengie. They
</item 19>

<item 20>
2012 British Academy Television Awards
The 2012 British Academy Television Awards (formally known as the Arqiva British Academy Television Awards) were held on 27 May 2012 at the Royal Festival Hall
in London.
</item 20>
=== END ITEM id=90577b4820db4fb3 ===

=== ITEM id=940eb60c695760ed ===
Gold sentences and facts:
Sentence 0: Adobe Flash Player Original author ( s ) FutureWave Macromedia Developer ( s ) Adobe Systems Initial release 1996 ; 22 years ago ( 1996 ) Stable release ( s ) ( ± ) Windows , macOS , Linux , Chrome OS 28.0. 0.137 / January 9 , 2018 ; 16 days ago ( 2018 - 01 - 09 ) Android 4.0. x 11.1. 115.81 / September 10 , 2013 ; 4 years ago ( 2013 - 09 - 10 ) Android 2. x and 3. x 11.1. 111.73 / September 10 , 2013 ; 4 years ago ( 2013 - 09 - 10 ) Solaris 11.2. 202.223 / March 28 , 2012 ; 5 years ago ( 2012 - 03 - 28 ) Preview release ( s ) ( ± ) Windows , macOS , Linux , Chrome OS 28.0. 0.152 Beta / January 24 , 2018 ; 1 day ago ( 2018 - 01 - 24 ) Written in C++ Operating system Windows , macOS , Linux , Chrome OS , Solaris , BlackBerry Tablet OS , Android , and Pocket PC Platform Web browsers and ActiveX - based software Available in Chinese Simplified , Chinese Traditional , English , French , German , Italian , Japanese , Polish , Russian , Spanish , Korean , and Turkish Type Run - time environment , Media player , and Browser extension License Freeware Website www.adobe.com/products/flashplayer.html
  Fact 0.0: Adobe Flash Player's original authors were FutureWave and Macromedia.
  Fact 0.1: Adobe Flash Player's developer is Adobe Systems.
  Fact 0.2: Adobe Flash Player's initial release was in 1996.
  Fact 0.3: Adobe Flash Player stable release 28.0.0.137 for Windows, macOS, Linux, and Chrome OS was released January 9, 2018.
  Fact 0.4: Adobe Flash Player stable release 11.1.115.81 for Android 4.0.x was released September 10, 2013.
  Fact 0.5: Adobe Flash Player stable release 11.1.111.73 for Android 2.x and 3.x was released September 10, 2013.
  Fact 0.6: Adobe Flash Player stable release 11.2.202.223 for Solaris was released March 28, 2012.
  Fact 0.7: Adobe Flash Player preview release 28.0.0.152 Beta for Windows, macOS, Linux, and Chrome OS was released January 24, 2018.
  Fact 0.8: Adobe Flash Player is written in C++.
  Fact 0.9: Adobe Flash Player runs on Windows, macOS, Linux, Chrome OS, Solaris, BlackBerry Tablet OS, Android, and Pocket PC.
  Fact 0.10: Adobe Flash Player's platform is web browsers and ActiveX-based software.
  Fact 0.11: Adobe Flash Player is available in Chinese Simplified, Chinese Traditional, English, French, German, Italian, Japanese, Polish, Russian, Spanish, Korean, and Turkish.
  Fact 0.12: Adobe Flash Player's type is run-time environment, media player, and browser extension.
  Fact 0.13: Adobe Flash Player is freeware.
  Fact 0.14: Adobe Flash Player's website is www.adobe.com/products/flashplayer.html.
Sentence 1: Availability on desktop operating systems Platform Latest version Browser support Windows XP and later Windows Server 2003 and later 28.0. 0.137 Firefox , Chrome , Chromium , Safari , Opera , Internet Explorer , Microsoft Edge Windows 2000 11.1. 102.55 ? Windows 98 and ME 9.0. 115.0 ? Windows 95 and NT 4 7.0. 14.0 ? Mac OS X 10.6 or later 28.0. 0.137 Firefox , Chrome , Chromium , Safari , Opera Mac OS X 10.5 10.3. 183.90 ? Classic Mac OS , PowerPC 7.0. 14.0 ? Classic Mac OS , 68k 5.0 ? Linux 28.0. 0.137 Firefox , Chrome , Chromium , Opera Solaris 11.2. 202.223 ?
  Fact 1.0: On Windows XP and later and Windows Server 2003 and later, the latest Adobe Flash Player version is 28.0.0.137.
  Fact 1.1: On Windows XP and later and Windows Server 2003 and later, Adobe Flash Player is supported in Firefox, Chrome, Chromium, Safari, Opera, Internet Explorer, and Microsoft Edge.
  Fact 1.2: On Windows 2000, the latest Adobe Flash Player version is 11.1.102.55, marked as uncertain in the source.
  Fact 1.3: On Windows 98 and ME, the latest Adobe Flash Player version is 9.0.115.0, marked as uncertain in the source.
  Fact 1.4: On Windows 95 and NT 4, the latest Adobe Flash Player version is 7.0.14.0, marked as uncertain in the source.
  Fact 1.5: On Mac OS X 10.6 or later, the latest Adobe Flash Player version is 28.0.0.137.
  Fact 1.6: On Mac OS X 10.6 or later, Adobe Flash Player is supported in Firefox, Chrome, Chromium, Safari, and Opera.
  Fact 1.7: On Mac OS X 10.5, the latest Adobe Flash Player version is 10.3.183.90, marked as uncertain in the source.
  Fact 1.8: On Classic Mac OS for PowerPC, the latest Adobe Flash Player version is 7.0.14.0, marked as uncertain in the source.
  Fact 1.9: On Classic Mac OS for 68k, the latest Adobe Flash Player version is 5.0, marked as uncertain in the source.
  Fact 1.10: On Linux, the latest Adobe Flash Player version is 28.0.0.137.
  Fact 1.11: On Linux, Adobe Flash Player is supported in Firefox, Chrome, Chromium, and Opera.
  Fact 1.12: On Solaris, the latest Adobe Flash Player version is 11.2.202.223, marked as uncertain in the source.

Retrieved items:
<item 1>
Adobe Flash Player
0.152 Beta / January 24 , 2018 ; 1 day ago ( 2018 - 01 - 24 ) Written in C++ Operating system Windows , macOS , Linux , Chrome OS , Solaris , BlackBerry Tablet
OS , Android , and Pocket PC Platform Web browsers and ActiveX - based software Available in Chinese Simplified , Chinese Traditional , English , French ,
German , Italian , Japanese , Polish , Russian , Spanish , Korean , and Turkish Type Run - time environment , Media player , and Browser extension License
Freeware Website www.adobe.com/products/flashplayer.html Adobe Flash Player ( labeled Shockwave Flash in Internet Explorer and Firefox ) is freeware software
for using content created on the Adobe Flash platform , including viewing multimedia , executing rich Internet applications , and streaming video and audio .
Flash Player can run from a web browser as a browser plug - in or on supported mobile devices . Flash Player was created by Macromedia and has been developed
and distributed by Adobe Systems since Adobe acquired Macromedia . Flash Player runs SWF files that can be created by the Adobe Animate and Adobe Flash
Professional authoring tools , by Adobe Flash Builder or by third party tools such as FlashDevelop .
</item 1>

<item 2>
Adobe Flash Player
adobe.com . Retrieved May 18 , 2012 . ^ Jump up to : `` Flash Player and Adobe AIR feature list '' . adobe.com . Retrieved May 9 , 2013 . Jump up ^ `` Flash
Player 12.0. 0.3 '' . Adobe Systems . November 14 , 2013 . Retrieved December 22 , 2013 . Jump up ^ `` Adobe Labs Downloads '' . Adobe . April 22 , 2015 .
Retrieved April 25 , 2015 . Jump up ^ `` Flash Player 13.0. 0.80 '' . Adobe Systems . January 28 , 2014 . Retrieved February 18 , 2014 . Jump up ^ `` 8 / 12 /
2014 -- Release -- Flash Player 14 '' . Adobe Systems . August 12 , 2014 . Retrieved January 12 , 2015 . Jump up ^ `` 11 / 11 / 2014 -- Release -- Flash Player
15 '' . Adobe Systems . November 11 , 2014 .
</item 2>

<item 3>
Adobe Flash Player
47.0 and Linux 9.0. 48.0 , codenamed Hotblack ) ( June 11 , 2007 ) Security Update Adobe Flash Player 9 Update 3 ( version 9.0. 115.0 , codenamed Moviestar or
Frogstar ) ( December 2007 ) H. 264 AAC ( HE - AAC , AAC Main Profile , and AAC - LC ) New Flash Video file format F4V based on the ISO base media file format (
MPEG - 4 Part 12 ) Support for container formats based on the ISO base media file format Last version for Windows 98 / ME and other platforms Adobe Flash Player
10 ( version 10.0. 12.36 , codenamed Astro ) ( October 15 , 2008 ) New Features 3D object transformations Custom filters via Pixel Bender Advanced text support
Speex audio codec Real Time Media Flow Protocol ( RTMFP ) Dynamic sound generation Vector data type Enhanced Features Larger bitmap support Graphics drawing API
Context menu Hardware acceleration Anti-aliasing engine ( Saffron 3.1 ) Read / write clipboard access WMODE Adobe Flash Player 10 ( version 10.0.
</item 3>

<item 4>
Adobe Flash Player
Adobe Systems . November 11 , 2014 . Retrieved January 12 , 2015 . Jump up ^ `` 12 / 9 / 2014 -- Release -- Flash Player 16 '' . Adobe Systems . December 9 ,
2014 . Retrieved January 12 , 2015 . Jump up ^ `` 12 / 3 / 2015 -- Release -- Flash Player 17 '' . Adobe Systems . March 12 , 2014 . Retrieved March 13 , 2015 .
Jump up ^ `` Adobe Security Bulletin '' . Retrieved March 25 , 2017 . Further reading ( edit ) Understanding Flash Player with Adobe Scout -- an article
discussing the internals of the player and the Adobe Scout profiling tool External links ( edit ) Adobe Flash Player Flash Tester ( explains official old
working version check ) Adobe Flash File formats ActionScript ( AS ) Action Message Format ( AMF ) Flash Video ( FLV ) Flash XML Graphics ( FXG ) Local shared
objects ( LSOs ) MXML Flash Movie ( SWF ) Flash Code Library ( SWC ) Software ( list ) Players Adobe AIR Adobe Flash Player OpenFL Gnash Lightspark
</item 4>

<item 5>
Adobe Flash
Adobe Flash Player Support Center . Retrieved October 1 , 2016 . ^ Jump up to : Adobe AIR Tech specs , Adobe.com ^ Jump up to : Adobe Flash Player Versions ,
Adobe.com ^ Jump up to : Get Adobe Air , Adobe.com ^ Jump up to : iOS features in Adobe AIR 2.6 , Adobe Devnet Jump up ^ `` Install Adobe AIR 2 -- 64 - bit
Linux '' . Retrieved May 22 , 2015 . Jump up ^ Generating a Windows installer for your AIR captive runtime application , Adobe Developer Connection ^ Jump up to
: Packaging a desktop native installer , Adobe Help Center Jump up ^ `` Post Adobe AIR app to Mac app store '' . ^ Jump up to : Using Flash Builder 4.5 to
package applications for Google Android devices , Adobe Developer Connection ^ Jump up to : Using Flash Builder 4.5 to package applications for Apple iOS
devices , Adobe Developer Connection ^ Jump up to : Using Flash Builder 4.5 to package applications for BlackBerry Tablet OS devices , Adobe Developer
Connection Jump up ^ Phil Nickinson ( April 27 , 2010 ) . `` Andy Rubin says Flash is coming in Froyo version of Android operating system '' .
</item 5>

<item 6>
Adobe Flash Player
( SWC ) Software ( list ) Players Adobe AIR Adobe Flash Player OpenFL Gnash Lightspark Gameswf Tamarin Animation tools Adobe Animate Toon Boom Moho GoAnimate
Stencyl Programming tools FlashDevelop Powerflasher FDT Apache Flex Haxe CrossBridge Adobe Scout FlashFirebug Libraries Starling Framework Away3D Flare3D
Stage3D PureMVC Ming List of Flex frameworks Converters Adobe Flash Media Live Encoder SWFTools swfmill Google Swiffy Adobe Wallaby Server - side Adobe Flash
Media Server Obsolete software Adobe Flash Builder Adobe Flash Catalyst Adobe Flash Lite SWFAddress SWFObject MTASC Scaleform GFx SWiSH Max Swift 3D
Papervision3D Ajax Animator Shumway Swfdec OpenLaszlo Related topics Comparison of HTML5 and Flash Apple and Adobe Flash controversy Flash animation films
television Protected Streaming Real - Time Messaging Protocol Real - Time Media Flow Protocol Developers FutureWave Software Macromedia Adobe Systems Adobe
Systems Software Suites Creative Cloud ( Creative Suite ) eLearning Suite Technical Communication Suite Desktop Animate Acrobat After Effects Brackets Edge Code
Edge Reflow Digital Editions Director Dreamweaver FrameMaker FreeHand Flash Player Flex Builder GoLive Illustrator InDesign Media Encoder Media Player Muse
</item 6>

<item 7>
Adobe Flash Player
Flash Player supports vector and raster graphics , 3D graphics , an embedded scripting language called ActionScript , and streaming of video and audio .
ActionScript is based on ECMAScript , and supports object - oriented code , and is similar to JavaScript . Flash Player has a wide user base , and is a common
format for games , animations , and graphical user interfaces ( GUIs ) embedded in web pages . Adobe stated in 2013 that more than 400 million out of over 1
billion connected desktops update to the new version of Flash Player within six weeks of release . Flash Player is distributed for free and its plug - in
versions are available for every major web browser and operating system . Google Chrome comes bundled with the sandboxed Adobe Flash plug - in and Windows 8 and
later come with their own integrated Flash Player ( for Internet Explorer and Edge ) . Flash Player has become increasingly criticized for its performance ,
consumption of battery on mobile devices , the number of security vulnerabilities that had been discovered in the software , and that Flash is a closed platform
.
</item 7>

<item 8>
Adobe Flash Player
264 / AVC software encoding for cameras Native 64 - bit Asynchronous bitmap decoding TLS secure sockets Desktop and mobile Stage Video hardware acceleration
Native extension libraries Desktop : Windows (. dll ) , OS X (. framework ) Mobile : Android (. jar , . so ) , iOS (. a ) JPEG XR decoding G. 711 audio
compression for telephony Protected HTTP Dynamic Streaming ( HDS ) Unlimited bitmap size LZMA SWF compression Mobile only H. 264 / AAC playback Front - facing
camera Background audio playback Device speaker control 16 - and 32 - bit color depth Adobe Flash Player 11.1 ( version 11.1. 102.55 , codenamed Anza ) (
November 10 , 2011 ) Last version of the web browser plug - in for mobile devices ( made for Android 2.2 to 4.0. 3 ) iOS 5 native extensions for AIR StageText :
Native text input UI for Android Security enhancements , last official version for Windows 2000 Adobe Flash Player 11.1 ( version 11.1. 102.62 ) ( March 5 ,
2012 ) Adobe Flash Player 11.2 ( version 11.2.
</item 8>

<item 9>
Adobe Flash Player
0.186 , codenamed ( Van Ness Avenue Van Ness ) ) ( December 13 , 2016 ) Adobe Flash Player 24 ( version 24.0. 0.194 ) ( January 10 , 2017 ) Adobe Flash Player
25 ( version 25.0. 0.127 , codenamed Webster ) ( March 14 , 2017 ) Adobe Flash Player 25 ( version 25.0. 0.148 ) ( April 11 , 2017 ) Adobe Flash Player 25 (
version 25.0. 0.163 ) ( April 20 , 2017 ) Adobe Flash Player 26 ( version 26.0. 0.131 , codenamed York ) ( June 13 , 2017 ) Adobe Flash Player 27 ( version
27.0. 0.130 , codenamed Zoe ) ( September 12 , 2017 ) Adobe Flash Player 27 ( version 27.0. 0.159 ) ( October 10 , 2017 ) Adobe Flash Player 28 ( version 28.0.
</item 9>

<item 10>
Adobe Flash Player
402.287 ) ( October 8 , 2012 ) Adobe Flash Player 11.5 Shared ByteArray Invoke Event enhancement ( for openurl ) Packaging multiple libraries in an ANE ( iOS )
Debug stack trace in release builds of Flash Player Statically link DRM ( desktop only ) Adobe Flash Player 11.6 ( codenamed Folsom ) Lossless video export from
standalone and authplay. dll Support for flash. display. graphics. readGraphicsData ( ) that returns a Vector of IGraphicsData Improve permissions UI related to
full screen keyboard access Prevent ActiveX abuse in Office documents Support file access in cloud on Windows Enhance multi-SWF support Migration certification
for ANEs RectangleTexture File API update so AIR apps conform to Apple data storage guidelines Separate sampler state for Stage3D Set device specific Retina
Display resolution ( iOS ) Adobe Flash Player 11.7 ( version 11.7. 700.169 , codenamed Geary ) ( April 9 , 2013 ) SharedObject.
</item 10>

<item 11>
Adobe Flash Player
Adobe AIR and Adobe Flash Player Team Blog . Adobe . Retrieved February 15 , 2014 . ^ Jump up to : `` Upcoming changes to Flash Player 's extended support
release '' . Adobe . March 5 , 2014 . Retrieved December 17 , 2014 . Jump up ^ `` Upcoming changes to Flash Player 's extended support release '' . Adobe . May
15 , 2015 . Retrieved September 30 , 2015 . Jump up ^ Campbell , Chris ( August 23 , 2016 ) . `` Where can I find the `` Extended Support Release '' of Flash
Player for Windows or Macintosh ? `` . forums.adobe.com . Adobe Systems . ^ Jump up to : Adobe Flash Player Versions , Adobe.com ^ Jump up to : `` Archived
Flash Player versions '' . Adobe . Retrieved February 18 , 2014 . Jump up ^ `` Flash Player 5 '' . System 7 Today . Retrieved October 15 , 2016 .
</item 11>

<item 12>
Adobe Flash
0.127 ( NPAPI ) , Flash Player 25.0. 0.127 ( PPAPI ) Firefox ( NPAPI ) / Chrome , Chromium , Opera ( PPAPI ) Adobe AIR ( edit ) The latest version of Adobe AIR
, version 18 , contains Adobe Flash Player 18 , and is available for Windows XP and later , as well as macOS . Official support for desktop Linux distributions
ceased in June 2011 with version 2.6 . Platform Installer file support App Store support Windows . air , . exe and . msi None macOS . air and . dmg With captive
runtime Android . apk Google Play iOS . ipa iTunes Store PlayBook . bar BlackBerry App World Mobile devices ( edit ) Flash Player ( edit ) Adobe Flash Player
was available for a variety of mobile operating systems , including Android ( between versions 2.2 and 4.0. 4 ) , Pocket PC / Windows CE , QNX ( e.g. on
BlackBerry PlayBook ) , Symbian , Palm OS , and webOS ( since version 2.0 ) . Flash Player for smart phones was made available to handset manufacturers at the
end of 2009 .
</item 12>

<item 13>
Adobe Flash Player
0.137 Firefox , Chrome , Chromium , Safari , Opera , Internet Explorer , Microsoft Edge Windows 2000 11.1. 102.55 ? Windows 98 and ME 9.0. 115.0 ? Windows 95
and NT 4 7.0. 14.0 ? Mac OS X 10.6 or later 28.0. 0.137 Firefox , Chrome , Chromium , Safari , Opera Mac OS X 10.5 10.3. 183.90 ? Classic Mac OS , PowerPC 7.0.
14.0 ? Classic Mac OS , 68k 5.0 ? Linux 28.0. 0.137 Firefox , Chrome , Chromium , Opera Solaris 11.2. 202.223 ? Mobile platforms ( edit ) Main article : Adobe
Integrated Runtime In 2011 , Flash Player had emerged as the de facto standard for online video publishing on the desktop , with adaptive bitrate video
streaming , DRM , and fullscreen support .
</item 13>

<item 14>
Adobe Flash Player
202.228 ) ( March 28 , 2012 ) Adobe Flash Player 11.2 ( version 11.2. 202.233 ) ( April 12 , 2012 ) Adobe Flash Player 11.2 ( version 11.2. 202.235 , codenamed
Brannan ) ( May 3 , 2012 ) The Windows version offers automatic updater options Dropped support of the browser plug - in for mobile devices ( Android ) .
Android app developers are encouraged to use Adobe Air and Android web developers should switch to HTML5 . Extended support for Flash player 11.2 on Solaris as
it is the last version to be supported . Adobe replaced Extended Support Release 11.2 on Linux with 24.0 on December 13 , 2016 . Adobe Flash Player 11.3 (
version 11.3. 300.257 ) ( June 8 , 2012 ) Adobe Flash Player 11.3 ( version 11.3. 300.262 ) ( June 21 , 2012 ) Adobe Flash Player 11.3 ( version 11.3.
</item 14>

<item 15>
Adobe Flash Player
Adobe Flash Player - wikipedia Adobe Flash Player Jump to : navigation , search Adobe Flash Player Original author ( s ) FutureWave Macromedia Developer ( s )
Adobe Systems Initial release 1996 ; 22 years ago ( 1996 ) Stable release ( s ) ( ± ) Windows , macOS , Linux , Chrome OS 28.0. 0.137 / January 9 , 2018 ; 16
days ago ( 2018 - 01 - 09 ) Android 4.0. x 11.1. 115.81 / September 10 , 2013 ; 4 years ago ( 2013 - 09 - 10 ) Android 2. x and 3. x 11.1. 111.73 / September 10
, 2013 ; 4 years ago ( 2013 - 09 - 10 ) Solaris 11.2. 202.223 / March 28 , 2012 ; 5 years ago ( 2012 - 03 - 28 ) Preview release ( s ) ( ± ) Windows , macOS ,
Linux , Chrome OS 28.0.
</item 15>

<item 16>
Adobe Flash Player
183.5 ) ( August 14 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 183.7 ) ( August 24 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 183.10 ) ( September
21 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 183.11 ) ( November 11 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 183.25 ) ( September 18 , 2012 )
Adobe Flash Player 10.3 ( version 10.3. 183.29 ) ( October 8 , 2012 ) Adobe Flash Player 11 ( version 11.0. 1.152 , codenamed Serrano ) ( October 4 , 2011 )
Desktop only Stage 3D accelerated graphics rendering Desktop : Windows ( DirectX 9 ) , OS X ( Intel processor only ) and Linux ( OpenGL 1.3 ) , SwiftShader
fallback Mobile : Android and iOS ( OpenGL ES 2 ) H.
</item 16>

<item 17>
Adobe Flash Player
Retrieved on March 11 , 2011 . Jump up ^ Symantec Global Internet Threat Report for 2009 , page 40 , `` In 2009 , Symantec documented 321 vulnerabilities
affecting plug - ins for Web browsers ( figure 9 ) . ActiveX technologies were affected by 134 vulnerabilities , which was the highest among the plug - in
technologies examined . Of the remaining technologies , Java SE had 84 vulnerabilities , Adobe Reader had 49 vulnerabilities , QuickTime had 27 vulnerabilities
, and Adobe Flash Player was subject to 23 vulnerabilities . The remaining four vulnerabilities affected extensions for Firefox . '' Jump up ^ `` Adobe Patches
Flash Zero - Day Exploited by Magnitude EK '' . April 7 , 2016 . Retrieved April 25 , 2016 . Jump up ^ `` Security Advisory for Adobe Flash Player '' . April 5
, 2016 . Retrieved April 25 , 2016 . Jump up ^ Update : Premium Features for Flash Player , Adobe AIR and FP Blog Jump up ^ `` Why will Premium Flash Player
Features Kill Flash ? '' . ASVGuy .
</item 17>

<item 18>
Adobe Flash Player
0.134 , codenamed Octavia ) ( March 12 , 2015 ) Control Panel improvements Installer improvements for Mac Adobe Flash Player 18 ( version 18.0. 0.160 ,
codenamed ( Presidio of San Francisco Presidio ) ) ( June 9 , 2015 ) Contains fixes for Adobe Security Bulletin APSB 15 -- 11 Adobe Flash Player 19 ( version
19.0. 0.185 , codenamed Quint ) ( September 21 , 2015 ) Adobe Flash Player 20 ( version 20.0. 0.228 , codenamed Rankin ) ( December 8 , 2015 ) Adobe Flash
Player 21 ( version 21.0. 0.182 , codenamed Sutter ) ( March 10 , 2016 ) Adobe Flash Player 22 ( version 22.0. 0.192 , codenamed Townsend ) ( June 16 , 2016 )
Adobe Flash Player 23 ( version 23.0. 0.164 , codenamed Underwood ) ( September 13 , 2016 ) Adobe Flash Player 24 ( version 24.0.
</item 18>

<item 19>
Adobe Flash Player
Macromedia Flash Player 8 ( version 8.0. 24.0 ) ( April 23 , 2006 ) Adobe Flash Player 9 ( version 9.0. 15.0 , codenamed Zaphod and formerly named Flash Player
8.5 ) ( June 22 , 2006 ) Introduction of ActionScript Virtual Machine 2 ( AVM2 ) with AVM1 retained for compatibility ActionScript 3 ( a superset of ECMAScript
3 ) via AVM2 E4X , which is a new approach to parsing XML Support for binary sockets Support for regular expressions and namespaces AVM2 donated to Mozilla
Foundation as open - source virtual machine named Tamarin Adobe Flash Player 9 Update 1 ( version 9.0. 28.0 , codenamed Marvin ) ( November 9 , 2006 ) Support
for fullscreen mode Adobe Flash Player 9 ( version 9.0. 45.0 ) ( March 27 , 2007 ) Support for Creative Suite 3 . Adobe Flash Player 9 Update 2 ( version Mac /
Windows 9.0. 47.0 and Linux 9.0.
</item 19>

<item 20>
Adobe Flash Player
0.11 , codenamed ( Atka ) ) ( November 16 , 2017 ) See also ( edit ) Adobe AIR Adobe Shockwave Apache Flex Microsoft Silverlight References and Notes ( edit ) ^
Jump up to : `` Adobe - Flash Player '' . Adobe.com . Adobe Systems . Retrieved 9 January 2018 . ^ Jump up to : `` Archived Flash Player versions '' . Adobe.com
. Adobe Systems . Retrieved 20 October 2015 . Jump up ^ `` Download Flash Player 28 Beta '' . labs.adobe.com . Adobe Systems . Retrieved 2018 - 01 - 25 . Jump
up ^ `` Adobe Flash Player Download '' . Adobe Systems . Retrieved August 10 , 2016 . Jump up ^ `` Why You Should Ditch Adobe Shockwave '' . Krebs on Security .
May 14 , 2014 . Retrieved February 21 , 2015 . Jump up ^ `` Adobe Flash Runtimes Statistics '' . Adobe Systems Incorporated . Retrieved January 2 , 2013 .
</item 20>
=== END ITEM id=940eb60c695760ed ===
