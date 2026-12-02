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

=== ITEM id=4daf132c8f983991 ===
Gold sentences and facts:
Sentence 0: Bumble and bumble Products, LLC is one of 27 brands owned by Estée Lauder Companies, Inc.
  Fact 0.0: Bumble and bumble Products, LLC is one of 27 brands.
  Fact 0.1: The 27 brands are owned by Estée Lauder Companies, Inc.
  Fact 0.2: Bumble and bumble Products, LLC is owned by Estée Lauder Companies, Inc.
Sentence 1:  The company owns a diverse portfolio of brands, distributed internationally through retail channels and digital commerce, and has its headquarters in Midtown Manhattan, New York City.
  Fact 1.0: Estée Lauder Companies, Inc. owns a diverse portfolio of brands.
  Fact 1.1: The brand portfolio is distributed internationally through retail channels.
  Fact 1.2: The brand portfolio is distributed internationally through digital commerce.
  Fact 1.3: Estée Lauder Companies, Inc. has its headquarters in Midtown Manhattan, New York City.

Retrieved items:
<item 1>
Bell Labs
Nokia Bell Labs (formerly named AT&T Bell Laboratories, Bell Telephone Laboratories and Bell Labs) is an American research and scientific development company,
owned by Finnish company Nokia.

 Its headquarters are located in Murray Hill, New Jersey, in addition to other laboratories around the rest of the United States and in other countries.
</item 1>

<item 2>
Shaver Transportation Company
The Shaver Transportation Company is an inland water freight transportation company based in Portland, Oregon, United States.

 The company was founded in 1880 and played a major role in the development of freight transport in the Portland area and along the Columbia.
</item 2>

<item 3>
Pershing Square Capital Management
Pershing Square Capital Management is an American hedge fund management company founded and run by Bill Ackman, located at 888 7th Avenue in New York.
</item 3>

<item 4>
Dun &amp; Bradstreet
Dun & Bradstreet, Inc. () is a company that provides commercial data, analytics and insights for business, headquartered in Short Hills, a community in
Millburn, New Jersey, US.

 It offers a wide range of products, and services for risk and finance, operations and supply, and sales and marketing professionals, as well as research and
insights on global business issues, serving customers in government and industries such as communications, technology, strategic financial services, and
retail/telecommunications/manufacturing markets.

 Often referred to as D&B, the company’s database contains more than 265 million business records worldwide.
</item 4>

<item 5>
Stanley Bing
Stanley Bing is the pen name of Gil Schwartz (born May 20, 1951 in New York, NY), a business humorist and novelist.

 He has written a column for "Fortune" magazine for more than twenty years, after having spent a decade at "Esquire".

 He is the author of thirteen books including "What Would Machiavelli Do?"

 and "The Curriculum", a satirical textbook for a business school that also offers lessons on the Web.

 Schwartz is the senior executive vice president of corporate communications and Chief Communications Officer for CBS.
</item 5>

<item 6>
HSBC
HSBC Holdings PLC is a British multinational banking and financial services holding company, tracing its origin to a hong in Hong Kong.

 It is the world's seventh largest bank by total assets and the largest in Europe with total assets of US$2.374 trillion (as of December 2016).

 It was established in its present form in London in 1991 by The Hongkong and Shanghai Banking Corporation Limited to act as a new group holding company.

 The origins of the bank lie mainly in Hong Kong and to a lesser extent in Shanghai, where branches were first opened in 1865.

 The HSBC name is derived from the initials of the Hongkong and Shanghai Banking Corporation.

 The company was first formally incorporated in 1866.

 The company continues to see both the United Kingdom and Hong Kong as its "home markets".
</item 6>

<item 7>
HSBC Building, the Bund
The HSBC Building (also known as the Municipal Government Building) is a six-floor neo-classical building in the Bund area of Shanghai, China.

 It served as the headquarters of the Shanghai branch of The Hongkong and Shanghai Banking Corporation from 1923 to 1955, and currently houses the Shanghai
Pudong Development Bank.

 The building is situated at number 12, the Bund.

 Designed by the British architecture firm Palmer & Turner Architects and Surveyors, construction of the building lasted from 5 May 1921 to 23 June 1923.
</item 7>

<item 8>
A. H. Belo
A. H. Belo Corporation is a Dallas-based media company that owns newspapers in North Texas.

 The current corporation was formed when Belo Corporation separated its broadcasting and publishing operations into two corporations.

 A. H. Belo also owns a part interest in Classified Ventures.

 Its CEO is Robert Decherd who had headed Belo before the spin-off.

 The company has its headquarters in the Belo Building in Downtown Dallas.
</item 8>

<item 9>
Estée Lauder Companies
The Estée Lauder Companies Inc. ( ) is an American manufacturer and marketer of prestige skincare, makeup, fragrance and hair care products.

 The company owns a diverse portfolio of brands, distributed internationally through retail channels and digital commerce, and has its headquarters in Midtown
Manhattan, New York City.
</item 9>

<item 10>
Walt Disney Studios Motion Pictures
Walt Disney Studios Motion Pictures (formerly Buena Vista Pictures Distribution and Buena Vista Film Distribution Company) is an American film distributor owned
by The Walt Disney Company.

 Established in 1953 as Buena Vista Film Distribution Company, the company handles theatrical distribution, marketing and promotion for films produced and
released by the Walt Disney Studios, including Walt Disney Pictures, Walt Disney Animation Studios, Pixar Animation Studios, DisneyToon Studios, Marvel Studios,
Lucasfilm, Disneynature, and Touchstone Pictures.

 The division took on its current name in late 2007, which before that had been Buena Vista Pictures Distribution since 1987.
</item 10>

<item 11>
Bumble and bumble
Bumble and bumble Products, LLC is one of 27 brands owned by Estée Lauder Companies, Inc.

 It was founded as a New York City hair salon in 1977 by hairdresser and entrepreneur Michael Gordon.

 The company operates two flagship salons in Manhattan: a midtown location on East 56th Street and on the top two floors of The House of Bumble in the
Meatpacking District.
</item 11>

<item 12>
Rubin Schron
Rubin Schron, who goes by Ruby, is a New York City real estate investor, landlord and the founder of Cammeby's International Group.

 He has a personal net worth of well over $10 billion, according to data company Real Capital Analytics.

 The portfolio of Cammeby's, which Schron founded in 1967, includes office buildings, market-rate and government-subsidized apartment complexes, nursing homes,
the 16-building complex in Sunset Park now known as Industry City, a stake in the bottom half of Woolworth Building and industrial properties scattered across
Long Island.

 In 2013, Schron made an unsolicited and unsuccessful offer to buy the Empire State Building for $2 billion, but he has not had problems closing many other
deals throughout his long career.

 In 2003, an investment group led by Schron paid $600 million for a portfolio of about 6,000 outer-borough apartments from Donald Trump.
</item 12>

<item 13>
Papa Murphy's
Papa Murphy's, a business based in Vancouver, Washington, United States, is a take-and-bake pizza company.

 It began in 1995 as the merger of two take-and-bake pizza companies: Papa Aldo's Pizza (founded in 1981) and Murphy's Pizza (founded in 1981).

 The company and its franchisees operate more than 1,300 outlets in the United States and Canada.

 Papa Murphy's is the fifth-largest pizza chain in the United States.
</item 13>

<item 14>
Cornerstone (agency)
Cornerstone is a New York-based creative lifestyle marketing and public relations agency with offices in New York City, Los Angeles, and London.

 It is helmed by co-CEOs Rob Stone and Jon Cohen.

 The company employs approximately 100 professionals worldwide, in addition to a network of field marketing representatives throughout the United States.
</item 14>

<item 15>
Universal Pictures
Universal Pictures (also referred to as Universal Studios or simply Universal) is an American film studio owned by Comcast through the Universal Filmed
Entertainment Group division of its wholly owned subsidiary NBCUniversal.

 The company was founded in 1912 by Carl Laemmle, Mark Dintenfass, Charles O. Baumann, Adam Kessel, Pat Powers, William Swanson, David Horsley, Robert H.
Cochrane, and Jules Brulatour, and is the oldest surviving film studio in the United States, the world's fourth oldest after Gaumont, Pathé and Nordisk Film,
and the oldest in terms of the overall film market .

 Its studios are located in Universal City, California, and its corporate offices are located in New York City.
</item 15>

<item 16>
New York Transportation Company
The New York Transportation Company (originally New York Electrical Vehicle Transportation Company) was a company incorporated in New Jersey in 1899 as the 'New
York Electrical Vehicle Transportation Company' which changed its name to the "New York Transportation Company" in 1902 and was wound up in 1936.

 From 1922 it was controlled by the 'Fifth Avenue Bus Securities Corporation' which was incorporated in Delaware in 1922 which was controlled by The Omnibus
Corporation also incorporated in Delaware.
</item 16>

<item 17>
Bombardier Inc.
Bombardier Inc. (] ) is a multinational aerospace and transportation company based in Montreal, Quebec, Canada.

 Starting as a maker of snow machines or snowmobiles, over the years it has grown into a large manufacturer of regional airliners, business jets, mass
transportation equipment, and recreational equipment, and a provider of financial services.
</item 17>

<item 18>
Panera Bread
Panera Bread Company is an American chain of bakery-café fast casual restaurants in the United States and Canada.

 Its headquarters are in Sunset Hills, Missouri, a suburb of St. Louis, and operates as Saint Louis Bread Company in the St. Louis metropolitan area.

 Offerings include soups, salads, pasta, sandwiches, specialty drinks, and bakery items.
</item 18>

<item 19>
Buena Vista (brand)
Buena Vista is a brand name which was historically often used for divisions and subsidiaries of The Walt Disney Company, whose primary studios, the Walt Disney
Studios, are located on Buena Vista Street in Burbank, California.

 (The studio lot is also home to the Company's corporate headquarters, the Team Disney Burbank building.)

 The logos for the various Buena Vista brands featured the "Buena Vista" wordmark superimposed over the Disney Castle image to signal the affiliation between
Buena Vista and Disney.

 The name literally means "good view" in Spanish.
</item 19>

<item 20>
Mike Long (American businessman)
Mike Long is an American business man, former CEO of several public companies, and currently a founding partner of Sulgrave Partners LLC.

 He served as the President and Chief Executive Officer of Continuum, an Austin, Texas IT consulting company, from 1991 to 1997, having started with Continuum
as a Director in 1983.

 In 1997, Long was named CEO of Healtheon Corporation (now WebMD), succeeding former CEO David Schnell.

 Long oversaw Healtheon's initial public offering, traveling between Europe and the United States to woo investors.

 Long was able to secure the required investment funds, and saw Healtheon's stock price rise from $8 to a high of $120.

 In 2002, Long was recruited to fix the financial struggles of Move, Inc., a company plagued by more than $4 billion in lawsuits and hemorrhaging tens of
millions of dollars a quarter.

 As Chief Executive Officer, Long was able to revive Homestore, Inc., by changing the business model, rebranding the company as Move, Inc. and returning it to
profitability.
</item 20>
=== END ITEM id=4daf132c8f983991 ===

=== ITEM id=dfdcf8a5a10acae1 ===
Gold sentences and facts:
Sentence 0: Compared to the acetabulum ( at the hip - joint ) the glenoid cavity is relatively shallow . This makes the shoulder joint prone to dislocation ( luxation ) . Strong glenohumeral ligaments and muscles prevents dislocation in most cases .
  Fact 0.0: The glenoid cavity is relatively shallow compared to the acetabulum, which is at the hip joint.
  Fact 0.1: The shallow glenoid cavity makes the shoulder joint prone to dislocation (luxation).
  Fact 0.2: Strong glenohumeral ligaments and muscles prevent dislocation in most cases.

Retrieved items:
<item 1>
Glenoid cavity
ISBN 1 - 4051 - 3413 - 5 . This article incorporates text in the public domain from the 20th edition of Gray 's Anatomy ( 1918 ) References ( edit ) Larson ,
Susan G. ( 2009 ) . `` Evolution of the Hominin Shoulder : Early Homo '' . In Grine , Frederick E. ; Fleagle , John G. ; Leakey , Richard E. The First Humans --
Origin and Early Evolution of the Genus Homo . Springer . doi : 10.1007 / 978 - 1 - 4020 - 9980 - 9 . ISBN 978 - 1 - 4020 - 9979 - 3 . ANATOMY & PHYSIOLOGY :
THE UNITY OF FORM AND FUNCTION , SIXTH EDITION Published by McGraw - Hill Written by Kenneth Saladin
http://www.ucsfhealth.org/conditions/glenoid_labrum_tear/index.html External links ( edit ) Wikimedia Commons has media related to Glenoid cavity . Diagram at
cerrocoso.edu Anatomy figure : 03 : 02 - 07 at Human Anatomy Online ,
</item 1>

<item 2>
Glenoid cavity
edu Anatomy figure : 03 : 02 - 07 at Human Anatomy Online , SUNY Downstate Medical Center Mechanics of Glenohumeral Instability at University of Washington
Department of Orthopaedics ( hide ) Bones of the arm Shoulder girdle , clavicle conoid tubercle trapezoid line costal tuberosity subclavian groove Scapula
fossae ( subscapular , supraspinatous , infraspinatous ) notches ( suprascapular , great scapular ) glenoid cavity tubercles ( infraglenoid , supraglenoid )
spine of scapula acromion coracoid process angles ( superior , inferior , lateral ) Humerus upper extremity : necks ( anatomical , surgical ) tubercles (
greater , lesser ) bicipital groove body : radial sulcus deltoid tuberosity lower extremity : capitulum trochlea epicondyles ( lateral , medial ) supracondylar
ridges ( lateral , medial ) fossae ( radial , coronoid , olecranon ) Forearm Radius near elbow ( head , tuberosity ) near wrist ( ulnar notch , styloid process
,
</item 2>

<item 3>
Middle cranial fossa
It is traversed by the squamosal , sphenoparietal , sphenosquamosal , and sphenopetrosal sutures . It houses the temporal lobes of the brain and the pituitary
gland . A middle fossa craniotomy is one means to surgically remove acoustic neuromas ( vestibular schwannoma ) growing within the internal auditory canal of
the temporal bone . Middle cranial fossa surgical anatomy as demonstrated in a right cadaver temporal bone by Dr Jack M Kartush - view from above . Contents (
hide ) 1 Middle part 2 Lateral parts 3 See also 4 References 5 Additional images 6 External links Middle part ( edit ) The middle part of the fossa presents ,
in front , the chiasmatic groove and tuberculum sellae ; the chiasmatic groove ends on either side at the optic foramen , which transmits the optic nerve and
ophthalmic artery to the orbital cavity . Behind the optic foramen the anterior clinoid process is directed backward and medialward and gives attachment to the
tentorium cerebelli .
</item 3>

<item 4>
Glenoid cavity
tuberosity ) near wrist ( ulnar notch , styloid process , Lister 's tubercle ) Ulna near elbow ( tuberosity , olecranon , coronoid process , radial notch ,
trochlear notch ) near wrist ( styloid process ) Hand Carpal bones scaphoid lunate triquetral pisiform trapezium trapezoid capitate hamate hamulus Metacarpal
bones 1st 2nd 3rd 4th 5th Phalanges proximal intermediate distal Retrieved from `` https://en.wikipedia.org/w/index.php?title=Glenoid_cavity&oldid=805938319 ''
Categories : Wikipedia articles incorporating text from the 20th edition of Gray 's Anatomy ( 1918 ) Shoulder Scapula Hidden categories : Articles containing
Greek - language text Medicine infobox template using GraySubject or GrayPage Medicine infobox template using Dorlands parameter Talk Contents About Wikipedia
Deutsch Español فارسی Français Galego Ido Italiano Magyar Português Svenska ไทย Українська Edit links This page was last edited on 18 October 2017 ,
</item 4>

<item 5>
Glenoid cavity
Glenoid cavity - wikipedia Glenoid cavity Jump to : navigation , search Glenoid cavity Costal surface of left scapula . Glenoid cavity shown in red . Glenoid
cavity shown in red . This cavity articulates with the head of the humerus . Details Identifiers Latin cavitas glenoidalis , fossa glenoidalis Dorlands /
Elsevier c_16 / 12220465 TA A02. 4.01. 019 FMA 23275 Anatomical terms of bone ( edit on Wikidata ) The glenoid cavity or glenoid fossa of scapula is a part of
the shoulder . It is a shallow , pyriform articular surface , which is located on the lateral angle of the scapula . It is directed laterally and forward and
articulates with the head of the humerus ; it is broader below than above and its vertical diameter is the longest . This cavity forms the glenohumeral joint
along with the humerus . This type of joint is classified as a synovial , ball and socket joint .
</item 5>

<item 6>
Glenoid cavity
Animation of glenohumeral joint . The muscle shown is supraspinatus muscle . See also ( edit ) Glenopolar angle Notes ( edit ) Jump up ^ The word glenoid is
pronounced / ˈɡliːnɔɪd / or / ˈɡlɛnɔɪd / ( both are common ) and is from Greek : gléne , `` socket '' , reflecting the shoulder joint 's ball - and - socket
form . References ( edit ) Jump up ^ `` Scapulohumeral Rhythm - Physiopedia , universal access to physiotherapy knowledge '' . www.physio-pedia.com . Retrieved
2016 - 09 - 01 . Jump up ^ Larson 2009 , p. 65 Jump up ^ Martin , A.J. ( 2006 ) . Introduction to the Study of Dinosaurs . Second Edition . Oxford , Blackwell
Publishing . pg. 299 - 300 . ISBN 1 - 4051 - 3413 - 5 .
</item 6>

<item 7>
Glenoid cavity
This type of joint is classified as a synovial , ball and socket joint . The humerus is held in place within the glenoid cavity by means of the long head of the
biceps tendon . This tendon originates on the superior margin of the glenoid cavity and loops over the shoulder , bracing humerus against the cavity . The
rotator cuff also reinforces this joint more specifically with the supraspinatus tendon to hold the head of the humerus in the glenoid cavity . The cavity
surface is covered with cartilage in the fresh state ; and its margins , slightly raised , give attachment to a fibrocartilaginous structure , the glenoid
labrum , which deepens the cavity . This cartilage is very susceptible to tearing . When torn , it is most commonly known as a SLAP lesion which is generally
caused by repetitive shoulder movements . Compared to the acetabulum ( at the hip - joint ) the glenoid cavity is relatively shallow . This makes the shoulder
joint prone to dislocation ( luxation ) . Strong glenohumeral ligaments and muscles prevents dislocation in most cases .
</item 7>

<item 8>
Glenoid cavity
Strong glenohumeral ligaments and muscles prevents dislocation in most cases . By being so shallow the glenoid cavity allows the shoulder joint to have the
greatest mobility of all joints in the body , allowing 120 degrees of unassisted flexion . Additional range of motion in shoulder flexion ( typically up to 180
degrees in humans ) is also accomplished by the great mobility of the scapula ( shoulder blade ) through a process known as scapulohumeral rhythm . Contents (
hide ) 1 Evolution 1.1 In dinosaurs 2 Additional images 3 See also 4 Notes 5 References 6 References 7 External links Evolution ( edit ) Interpretations of the
fossil remains of Australopithecus africanas ( STS 7 ) and A. afarensis ( AL 288 - 1 ; a.k.a. Lucy ) suggest that the glenoid fossa was oriented more cranially
in these species than in modern humans .
</item 8>

<item 9>
Glenoid cavity
at 16 : 19 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 9>

<item 10>
Glenoid cavity
This reflects the importance of overhead limb postures and suggests a retention of arboreal adaptations in these hominoid primates , whereas the lateral
orientation of the glenoid in modern humans reflects the typical lowered position of the arm . In dinosaurs ( edit ) In dinosaurs the main bones of the pectoral
girdle were the scapula ( shoulder blade ) and the coracoid , both of which directly articulated with the clavicle . The place on the scapula where it
articulated with the humerus ( upper bone of the forelimb ) is called the glenoid . The glenoid is important because it defines the range of motion of the
humerus . Additional images ( edit ) Left scapula . Glenoid cavity shown in red . Animation . Glenoid cavity shown in red . Glenoid fossa of right side .
Anterior view of left scapula showing glenoid cavity `` 2 '' Animation of shoulder joint . The muscles shown are subscapularis muscle ( at right ) ,
infraspinatus muscle ( at top left ) , teres minor muscle ( at bottom left ) .
</item 10>
=== END ITEM id=dfdcf8a5a10acae1 ===

=== ITEM id=18a17c636fb5d243 ===
Gold sentences and facts:
Sentence 0: Rolf Martin Theodor Dahlgren (7 July 1932 – 14 February 1987) was a Swedish-Danish botanist, professor at the University of Copenhagen from 1973 to his death.
  Fact 0.0: Rolf Martin Theodor Dahlgren was born on 7 July 1932.
  Fact 0.1: Rolf Martin Theodor Dahlgren died on 14 February 1987.
  Fact 0.2: Rolf Martin Theodor Dahlgren was a Swedish-Danish botanist.
  Fact 0.3: Rolf Martin Theodor Dahlgren was a professor at the University of Copenhagen.
  Fact 0.4: Rolf Martin Theodor Dahlgren was a professor at the University of Copenhagen from 1973 until his death.
Sentence 1:  The university has 23,473 undergraduate students, 17,398 postgraduate students, 2,968 doctoral students and over 9,000 employees.
  Fact 1.0: The university has 23,473 undergraduate students.
  Fact 1.1: The university has 17,398 postgraduate students.
  Fact 1.2: The university has 2,968 doctoral students.
  Fact 1.3: The university has over 9,000 employees.

Retrieved items:
<item 1>
Rolf M. Zinkernagel
Rolf Martin Zinkernagel {'1': ", '2': ", '3': ", '4': "} (born January 6, 1944 in Riehen, Basel-Stadt, Switzerland) is Professor of Experimental Immunology at
the University of Zurich.

 He was awarded the Nobel Prize in Physiology or Medicine in 1996 for the discovery of how the immune system recognizes virus-infected cells.
</item 1>

<item 2>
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
</item 2>

<item 3>
Ebba Witt-Brattström
Ebba Witt-Brattström (born 1953) is a Swedish scholar in comparative literature.

 She is Professor of Literature and head of department at Södertörn University outside Stockholm, and a well-known feminist.

 In the 1970s she was a member of the feminist organisation Grupp 8, and in 2005 she was one of the founders of the feminist political organisation and party
Feministiskt Initiativ, although she later distanced herself from the organisation and criticized its alleged strong left-wing tendencies.
</item 3>

<item 4>
List of Nobel laureates in Physiology or Medicine
Each recipient receives a medal, a diploma and a monetary award that has varied throughout the years.

 In 1901, von Behring received 150,782 SEK, which is equal to 7,731,004 SEK in December 2008.

 In 2013, the prize was awarded to James E. Rothman, Randy W. Schekman and Thomas C. Südhof; they were recognised "after discovering how cells precisely
transport material".

 The award is presented in Stockholm at an annual ceremony on December 10, the anniversary of Nobel's death.
</item 4>

<item 5>
Walter Dornberger
Major-General Dr. Walter Robert Dornberger (6 September 1895 – 27 June 1980) was a German Army artillery officer whose career spanned World War I and World War
II.

 He was a leader of Nazi Germany's V-2 rocket program and other projects at the Peenemünde Army Research Center.
</item 5>

<item 6>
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
</item 6>

<item 7>
Dimitrije Đorđević (historian)
Đorđević was awarded his doctorate in 1962.

 In 1970, Đorđević took up a position as a Full Professor of History at the University of California, Santa Barbara, joining a strong faculty in European
History including Joachim Remak, Leonard Marsak, and C. Warren Hollister.

 He was elected a member of the Serbian Academy of Science and Arts in 1985.

 A popular undergraduate lecturer and graduate mentor at the University of California, Santa Barbara, in 1992 many of his former students contributed to his
"Festschrift" entitled "Scholar, Patriot, Mentor: Historical Essays in Honor of Dimitrije Djordjevic".

 In retirement, Đorđević published his autobiography, "Scars and Memory: Four Lives in One Lifetime", describing his World War II and post World War II
experiences.

 Professor Đorđević died in Santa Barbara on March 5, 2009.
</item 7>

<item 8>
Ekhard Salje
Ekhard Karl Hermann Salje, FRS (born 1946) is Professor of Mineralogy and Petrology and former Head of the Department of Earth Sciences, Cambridge University.
</item 8>

<item 9>
Walt Disney's Treasury of Classic Tales
Walt Disney's Treasury of Classic Tales is an American Sunday comic strip, which ran in newspapers from 13 July 1952 until 15 February 1987.

 Each story adapted a different Disney film, such as Darby O'Gill and the Little People, Peter Pan, or Davy Crockett.

 It was run in relatively few papers with 58 in 1957 and 55 in 1966 and was principally a vehicle for promoting new and re-released Disney films.
</item 9>

<item 10>
John D. Odegard School of Aerospace Sciences
The John D. Odegard School of Aerospace Sciences (UND Aerospace) is a multidisciplinary college within the University of North Dakota (UND) in Grand Forks,
North Dakota.

 The school was formed in 1968.

 The majority of the school's fleet of over 120 aircraft is based at nearby Grand Forks International Airport and is the largest fleet of civilian flight
training aircraft in North America.

 UND Aerospace also operates flight training centers in Crookston, Minnesota, and Phoenix, Arizona.

 Today, the school has many aerospace-related programs including commercial aviation (fixed wing and rotorcraft), air traffic control, airport management, Space
Studies, Computer Science, Atmospheric Sciences, and Earth System Science & Policy.

 Currently, the school has over 500 faculty and 1,900 students making it the second largest of UND’s degree-granting colleges.

 The present dean of the school is Dr. Paul Lindseth.
</item 10>

<item 11>
Theodor von Heuglin
Martin Theodor von Heuglin (20 March 1824, Hirschlanden, Württemberg – 5 November 1876), was a German explorer and ornithologist.
</item 11>

<item 12>
Ulrich Walter
Prof. Dr. Ulrich Hans Walter (born February 9, 1954) is a German physicist/engineer and a former DFVLR astronaut.
</item 12>

<item 13>
Nesna University College
Nesna University College (Norwegian: "Høgskolen i Nesna" or "HiNe" ) is a university college, a Norwegian state institution of higher education.

 It is one of the 24 Norwegian state university colleges, and is located in the municipality of Nesna in Helgeland, Nordland county.

 It was established in 1918 as Nesna Teachers' College, and was reorganised as a state university college on 1 August 1994 following the university college
reform.

 Today, the university college has approximately 1200 students and 130 employees.

 The original teachers' college was established in 1918 by the local priest, Ivar Hjellvik, making it the second oldest institution of higher education in
Northern Norway.

 This university college has permanent satellite campuses in the neighboring towns of Mo i Rana and Sandnessjøen.

 Nesna University College hosts the Nordic Women's University.
</item 13>

<item 14>
David H. Bailey
David Harold Bailey (born 1948) is a mathematician and computer scientist.

 He received his B.S. in mathematics from Brigham Young University in 1972 and his Ph.D. in mathematics from Stanford University in 1976.

 He worked for 14 years as a computer scientist at NASA Ames Research Center, but since 1998 has been at the Lawrence Berkeley National Laboratory.

 He is now officially retired, but continues as an active researcher.

 He is also a Research Associate at the University of California, Davis, Department of Computer Science.
</item 14>

<item 15>
University of Delaware
The University of Delaware (colloquially "UD") is the largest university in Delaware.

 The main campus is in Newark, with satellite campuses in Dover, Wilmington, Lewes, and Georgetown.

 It is considered a large institution with approximately 18,500 undergraduate and 4,500 graduate students. UD is a privately governed university which receives
public funding for being a land-grant, sea-grant, space-grant and urban-grant state-supported research institution.
</item 15>

<item 16>
Rolf Dahlgren
Rolf Martin Theodor Dahlgren (7 July 1932 – 14 February 1987) was a Swedish-Danish botanist, professor at the University of Copenhagen from 1973 to his death.
</item 16>

<item 17>
University of Copenhagen
The University of Copenhagen (UCPH) (Danish: "Københavns Universitet" ) is the oldest university and research institution in Denmark.

 Founded in 1479 as a studium generale, it is the second oldest institution for higher education in Scandinavia after Uppsala University (1477).

 The university has 23,473 undergraduate students, 17,398 postgraduate students, 2,968 doctoral students and over 9,000 employees.

 The university has four campuses located in and around Copenhagen, with the headquarters located in central Copenhagen.

 Most courses are taught in Danish; however, many courses are also offered in English and a few in German.

 The university has several thousands of foreign students, about half of whom come from Nordic countries.
</item 17>

<item 18>
Gertrud Dahlgren
Gertrud Dahlgren (1931–2009) was a Swedish botanist.

 She was born at Klippan in Scania, and after graduating from university at Helsingborg went to the University of Lund for graduate studies.

 There she obtained her M.Sc.

 in chemistry and biology.

 She was married to fellow botanist Rolf Dahlgren (1932–1987), who was killed in a car accident.

 The couple had three children, Susanna, Helena and Fredrik.

 She died in December 2009 at the age of 78.
</item 18>

<item 19>
Duncan Haldane
Frederick Duncan Michael Haldane {'1': ", '2': ", '3': ", '4': "} (born 14 September 1951), known as F. Duncan Haldane, is a British born physicist who is
Eugene Higgins Professor of Physics at the physics department of Princeton University, and a Distinguished Visiting Research Chair at Perimeter Institute for
Theoretical Physics.

 He won the 2016 Nobel Prize in Physics with David J. Thouless and John Michael Kosterlitz.
</item 19>

<item 20>
Dalhousie University
Dalhousie University (commonly known as Dal) is a public research university in Nova Scotia, Canada, with three campuses in Halifax, a fourth in Bible Hill, and
medical teaching facilities in Saint John, New Brunswick.

 Dalhousie offers more than 4,000 courses and 180 degree programs in twelve undergraduate, graduate, and professional faculties.

 The university is a member of the U15, a group of research-intensive universities in Canada.
</item 20>
=== END ITEM id=18a17c636fb5d243 ===

=== ITEM id=f1c2a4d472df5599 ===
Gold sentences and facts:
Sentence 0: ( hide ) Climate data for The South Pole Month Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec Year Record high ° C ( ° F ) − 14.4 ( 6.1 ) − 20.6 ( − 5.1 ) − 26.7 ( − 16.1 ) − 27.8 ( − 18 ) − 25.1 ( − 13.2 ) − 28.8 ( − 19.8 ) − 33.9 ( − 29 ) − 32.8 ( − 27 ) − 29.3 ( − 20.7 ) − 25.1 ( − 13.2 ) − 18.9 ( − 2 ) − 12.3 ( 9.9 ) − 12.3 ( 9.9 ) Average high ° C ( ° F ) − 26.0 ( − 14.8 ) − 37.9 ( − 36.2 ) − 49.6 ( − 57.3 ) − 53.0 ( − 63.4 ) − 53.6 ( − 64.5 ) − 54.5 ( − 66.1 ) − 55.2 ( − 67.4 ) − 54.9 ( − 66.8 ) − 54.4 ( − 65.9 ) − 48.4 ( − 55.1 ) − 36.2 ( − 33.2 ) − 26.3 ( − 15.3 ) − 45.8 ( − 50.4 ) Daily mean ° C ( ° F ) − 28.4 ( − 19.1 ) − 40.9 ( − 41.6 ) − 53.7 ( − 64.7 ) − 57.8 ( − 72 ) − 58.0 ( − 72.4 ) − 58.9 ( − 74 ) − 59.8 ( − 75.6 ) − 59.7 ( − 75.5 ) − 59.1 ( − 74.4 ) − 51.6 ( − 60.9 ) − 38.2 ( − 36.8 ) − 28.0 ( − 18.4 ) − 49.5 ( − 57.1 ) Average low ° C ( ° F ) − 29.6 ( − 21.3 ) − 43.1 ( − 45.6 ) − 56.8 ( − 70.2 ) − 60.9 ( − 77.6 ) − 61.5 ( − 78.7 ) − 62.8 ( − 81 ) − 63.4 ( − 82.1 ) − 63.2 ( − 81.8 ) − 61.7 ( − 79.1 ) − 54.3 ( − 65.7 ) − 40.1 ( − 40.2 ) − 29.1 ( − 20.4 ) − 52.2 ( − 62 ) Record low ° C ( ° F ) − 41.1 ( − 42 ) − 58.9 ( − 74 ) − 71.1 ( − 96 ) − 75.0 ( − 103 ) − 78.3 ( − 108.9 ) − 82.8 ( − 117 ) − 80.6 ( − 113.1 ) − 79.3 ( − 110.7 ) − 79.4 ( − 110.9 ) − 72.0 ( − 97.6 ) − 55.0 ( − 67 ) − 41.1 ( − 42 ) − 82.8 ( − 117 ) Average precipitation mm ( inches ) 0.3 ( 0.012 ) 0.6 ( 0.024 ) 0.2 ( 0.008 ) 0.1 ( 0.004 ) 0.2 ( 0.008 ) 0.1 ( 0.004 ) Trace Trace 0.1 ( 0.004 ) 0.1 ( 0.004 ) 0.1 ( 0.004 ) 0.3 ( 0.012 ) 2.3 ( 0.091 ) Average precipitation days ( ≥ 0.1 mm ) 0.2 0.3 0.2 0.0 0.2 0.1 0.0 0.0 0.1 0.1 0.1 0.3 1.6 Average snowy days 22.0 19.6 13.6 11.4 17.2 17.3 18.2 17.5 11.7 16.7 16.9 20.6 203.0 Mean monthly sunshine hours 406.1 497.2 195.3 0.0 0.0 0.0 0.0 0.0 34.1 390.6 558.0 616.9 2,698.2 Mean daily sunshine hours 13.1 17.6 6.3 0.0 0.0 0.0 0.0 0.0 1.1 12.6 18.6 19.9 7.4 Source # 1 : Pogoda.ru.net ( temperatures , 1981 -- 2010 , extremes 1957 -- present ) Source # 2 : Deutscher Wetterdienst ( precipitation 1957 -- 1988 and sun 1978 -- 1993 ) , NOAA ( snowy days data , 1961 -- 1988 )
  Fact 0.0: The climate data table is for The South Pole.
  Fact 0.1: The record high temperatures at The South Pole in degrees Celsius (Fahrenheit) are -14.4 (6.1) in January, -20.6 (-5.1) in February, -26.7 (-16.1) in March, -27.8 (-18) in April, -25.1 (-13.2) in May, -28.8 (-19.8) in June, -33.9 (-29) in July, -32.8 (-27) in August, -29.3 (-20.7) in September, -25.1 (-13.2) in October, -18.9 (-2) in November and -12.3 (9.9) in December.
  Fact 0.2: The record high temperature for the year at The South Pole is -12.3 (9.9) degrees Celsius (Fahrenheit).
  Fact 0.3: The average high temperatures at The South Pole in degrees Celsius (Fahrenheit) are -26.0 (-14.8) in January, -37.9 (-36.2) in February, -49.6 (-57.3) in March, -53.0 (-63.4) in April, -53.6 (-64.5) in May, -54.5 (-66.1) in June, -55.2 (-67.4) in July, -54.9 (-66.8) in August, -54.4 (-65.9) in September, -48.4 (-55.1) in October, -36.2 (-33.2) in November and -26.3 (-15.3) in December.
  Fact 0.4: The average high temperature for the year at The South Pole is -45.8 (-50.4) degrees Celsius (Fahrenheit).
  Fact 0.5: The daily mean temperatures at The South Pole in degrees Celsius (Fahrenheit) are -28.4 (-19.1) in January, -40.9 (-41.6) in February, -53.7 (-64.7) in March, -57.8 (-72) in April, -58.0 (-72.4) in May, -58.9 (-74) in June, -59.8 (-75.6) in July, -59.7 (-75.5) in August, -59.1 (-74.4) in September, -51.6 (-60.9) in October, -38.2 (-36.8) in November and -28.0 (-18.4) in December.
  Fact 0.6: The daily mean temperature for the year at The South Pole is -49.5 (-57.1) degrees Celsius (Fahrenheit).
  Fact 0.7: The average low temperatures at The South Pole in degrees Celsius (Fahrenheit) are -29.6 (-21.3) in January, -43.1 (-45.6) in February, -56.8 (-70.2) in March, -60.9 (-77.6) in April, -61.5 (-78.7) in May, -62.8 (-81) in June, -63.4 (-82.1) in July, -63.2 (-81.8) in August, -61.7 (-79.1) in September, -54.3 (-65.7) in October, -40.1 (-40.2) in November and -29.1 (-20.4) in December.
  Fact 0.8: The average low temperature for the year at The South Pole is -52.2 (-62) degrees Celsius (Fahrenheit).
  Fact 0.9: The record low temperatures at The South Pole in degrees Celsius (Fahrenheit) are -41.1 (-42) in January, -58.9 (-74) in February, -71.1 (-96) in March, -75.0 (-103) in April, -78.3 (-108.9) in May, -82.8 (-117) in June, -80.6 (-113.1) in July, -79.3 (-110.7) in August, -79.4 (-110.9) in September, -72.0 (-97.6) in October, -55.0 (-67) in November and -41.1 (-42) in December.
  Fact 0.10: The record low temperature for the year at The South Pole is -82.8 (-117) degrees Celsius (Fahrenheit).
  Fact 0.11: The average precipitation at The South Pole in millimeters (inches) is 0.3 (0.012) in January, 0.6 (0.024) in February, 0.2 (0.008) in March, 0.1 (0.004) in April, 0.2 (0.008) in May, 0.1 (0.004) in June, Trace in July, Trace in August, 0.1 (0.004) in September, 0.1 (0.004) in October, 0.1 (0.004) in November and 0.3 (0.012) in December.
  Fact 0.12: The average precipitation for the year at The South Pole is 2.3 (0.091) millimeters (inches).
  Fact 0.13: The average number of days with precipitation of at least 0.1 mm at The South Pole is 0.2 in January, 0.3 in February, 0.2 in March, 0.0 in April, 0.2 in May, 0.1 in June, 0.0 in July, 0.0 in August, 0.1 in September, 0.1 in October, 0.1 in November and 0.3 in December.
  Fact 0.14: The average number of days with precipitation of at least 0.1 mm at The South Pole is 1.6 for the year.
  Fact 0.15: The average number of snowy days at The South Pole is 22.0 in January, 19.6 in February, 13.6 in March, 11.4 in April, 17.2 in May, 17.3 in June, 18.2 in July, 17.5 in August, 11.7 in September, 16.7 in October, 16.9 in November and 20.6 in December.
  Fact 0.16: The average number of snowy days at The South Pole is 203.0 for the year.
  Fact 0.17: The mean monthly sunshine hours at The South Pole are 406.1 in January, 497.2 in February, 195.3 in March, 0.0 in April, 0.0 in May, 0.0 in June, 0.0 in July, 0.0 in August, 34.1 in September, 390.6 in October, 558.0 in November and 616.9 in December.
  Fact 0.18: The mean monthly sunshine hours at The South Pole total 2,698.2 for the year.
  Fact 0.19: The mean daily sunshine hours at The South Pole are 13.1 in January, 17.6 in February, 6.3 in March, 0.0 in April, 0.0 in May, 0.0 in June, 0.0 in July, 0.0 in August, 1.1 in September, 12.6 in October, 18.6 in November and 19.9 in December.
  Fact 0.20: The mean daily sunshine hours at The South Pole are 7.4 for the year.
  Fact 0.21: Source 1 for the data is Pogoda.ru.net, for temperatures from 1981 to 2010 and extremes from 1957 to present.
  Fact 0.22: Source 2 for the data is Deutscher Wetterdienst, for precipitation from 1957 to 1988 and sun from 1978 to 1993.
  Fact 0.23: Source 2 also includes NOAA, for snowy days data from 1961 to 1988.

Retrieved items:
<item 1>
South Pole
However , it is always low in the sky , reaching a maximum of 23.5 ° in December . Much of the sunlight that does reach the surface is reflected by the white
snow . This lack of warmth from the sun , combined with the high altitude ( about 2,800 metres ( 9,200 ft ) ) , means that the South Pole has one of the coldest
climates on Earth ( though it is not quite the coldest ; that record goes to the region in the vicinity of the Vostok Station , also in Antarctica , which lies
at a higher elevation ) . Temperatures at the South Pole are much lower than at the North Pole , primarily because the South Pole is located at altitude in the
middle of a continental land mass , while the North Pole is at sea level in the middle of an ocean , which acts as a reservoir of heat . The South Pole is at an
altitude of 9,300 feet ( 2,800 m ) but feels like 11,000 feet ( 3,400 m ). . Centrifugal force from the spin of the planet pulls the atmosphere toward the
equator .
</item 1>

<item 2>
South Pole
The highest temperature ever recorded at the Amundsen -- Scott South Pole Station was − 12.3 ° C ( 9.9 ° F ) on Christmas Day , 2011 , and the lowest was − 82.8
° C ( − 117.0 ° F ) on June 23 , 1982 ( for comparison , the lowest temperature directly recorded anywhere on earth was − 89.2 ° C ( − 128.6 ° F ) at Vostok
Station on July 21 , 1983 , though − 93.2 ° C ( − 135.8 ° F ) was measured indirectly by satellite in East Antarctica between Dome A and Dome F in August 2010 )
. The South Pole has a desert climate , receiving very little precipitation . Air humidity is near zero . However , high winds can cause the blowing of snowfall
, and the accumulation of snow amounts to about 20 cm ( 8 in ) per year . The former dome seen in pictures of the Amundsen -- Scott station is partially buried
due to snow storms , and the entrance to the dome had to be regularly bulldozed to uncover it .
</item 2>

<item 3>
South Pole
Deutscher Wetterdienst . Retrieved 5 April 2017 . Jump up ^ `` Amundsen -- Scott Climate Normals 1961 − 1990 '' . National Oceanic and Atmospheric
Administration . Retrieved 5 April 2017 . Jump up ^ Mark Sabbatini , `` Non-human life form seen at Pole '' , The Antarctic Sun , 5 January 2003 . Jump up ^ ``
Snow microbes found at South Pole '' , BBC News , 10 July 2000 External links ( edit ) Wikimedia Commons has media related to South Pole . Wikivoyage has a
travel guide for South Pole . NOAA South Pole Webcam 360 ° Panoramas of the South Pole Images of this location are available at the Degree Confluence Project
South Pole Photo Gallery Poles by the Australian Antarctic Division The Antarctic Sun -- Online news source for the U.S. Antarctic Program Big Dead Place UK
team makes polar trek history -- BBC News article on first expedition to Pole of Inaccessibility without mechanical assistance Listen to Ernest Shackleton
describing his 1908 South Pole Expedition , and read more about the recording on ( australianscreen online ) .
</item 3>

<item 4>
South Pole
5 ) − 59.1 ( − 74.4 ) − 51.6 ( − 60.9 ) − 38.2 ( − 36.8 ) − 28.0 ( − 18.4 ) − 49.5 ( − 57.1 ) Average low ° C ( ° F ) − 29.6 ( − 21.3 ) − 43.1 ( − 45.6 ) − 56.8
( − 70.2 ) − 60.9 ( − 77.6 ) − 61.5 ( − 78.7 ) − 62.8 ( − 81 ) − 63.4 ( − 82.1 ) − 63.2 ( − 81.8 ) − 61.7 ( − 79.1 ) − 54.3 ( − 65.7 ) − 40.1 ( − 40.2 ) − 29.1
( − 20.4 ) − 52.2 ( − 62 ) Record low ° C ( ° F ) − 41.1 ( − 42 ) − 58.
</item 4>

<item 5>
The Geographic South Pole is Earth’s southernmost surface point, where its rotational axis meets Antarctica, opposite the North Pole. It lies at the center of
the Southern Hemisphere and is distinct from the South Magnetic Pole. Because Earth’s axis wobbles slightly, the precise pole shifts. The United States’
Amundsen–Scott South Pole Station has been permanently staffed since 1956.
</item 5>

<item 6>
South Pole
The Geographic South Pole is distinct from the South Magnetic Pole , the position of which is defined based on the Earth 's magnetic field . The South Pole is
at the center of the Southern Hemisphere . Contents ( hide ) 1 Geography 1.1 Ceremonial South Pole 1.2 Historic monuments 2 Exploration 2.1 Pre-1900 2.2 1900 --
1950 2.3 1950 -- present 3 Climate and day and night 4 Time 5 Flora and fauna 6 See also 7 References 8 External links Geography ( edit ) The Ceremonial South
Pole in 1998 . The Ceremonial South Pole as of February 2008 . For most purposes , the Geographic South Pole is defined as the southern point of the two points
where the Earth 's axis of rotation intersects its surface ( the other being the Geographic North Pole ) . However , the Earth 's axis of rotation is actually
subject to very small `` wobbles '' ( polar motion ) , so this definition is not adequate for very precise work .
</item 6>

<item 7>
South Pole
0 0.0 1.1 12.6 18.6 19.9 7.4 Source # 1 : Pogoda.ru.net ( temperatures , 1981 -- 2010 , extremes 1957 -- present ) Source # 2 : Deutscher Wetterdienst (
precipitation 1957 -- 1988 and sun 1978 -- 1993 ) , NOAA ( snowy days data , 1961 -- 1988 ) Time ( edit ) In most places on Earth , local time is determined by
longitude , such that the time of day is more - or-less synchronised to the position of the sun in the sky ( for example , at midday the sun is roughly at its
highest ) . This line of reasoning fails at the South Pole , where the sun rises and sets only once per year , and all lines of longitude , and hence all time
zones , converge . There is no a priori reason for placing the South Pole in any particular time zone , but as a matter of practical convenience the Amundsen --
Scott South Pole Station keeps New Zealand Time ( UTC + 12 ) .
</item 7>

<item 8>
South Pole
2 ) − 49.6 ( − 57.3 ) − 53.0 ( − 63.4 ) − 53.6 ( − 64.5 ) − 54.5 ( − 66.1 ) − 55.2 ( − 67.4 ) − 54.9 ( − 66.8 ) − 54.4 ( − 65.9 ) − 48.4 ( − 55.1 ) − 36.2 ( −
33.2 ) − 26.3 ( − 15.3 ) − 45.8 ( − 50.4 ) Daily mean ° C ( ° F ) − 28.4 ( − 19.1 ) − 40.9 ( − 41.6 ) − 53.7 ( − 64.7 ) − 57.8 ( − 72 ) − 58.0 ( − 72.4 ) − 58.9
( − 74 ) − 59.8 ( − 75.6 ) − 59.7 ( − 75.5 ) − 59.1 ( − 74.4 ) − 51.
</item 8>

<item 9>
Newer South Pole buildings are elevated on stilts to prevent snow from accumulating against their walls. The climate table lists monthly temperature records and
averages, showing extreme cold: the annual average low is −52.2°C, and the highest recorded temperature is only −12.3°C. The supplied data is incomplete.
</item 9>

<item 10>
North Pole
However , a freak storm caused the temperature to reach 0.7 ° C ( 33 ° F ) for a time at a World Meteorological Organization buoy , located at 87.45 ° N , on
December 30 , 2015 . It was estimated that the temperature at the North Pole was between 30 and 35 ° F ( − 1 and 2 ° C ) during the storm . Summer temperatures
( June , July , and August ) average around the freezing point ( 0 ° C ( 32 ° F ) ) . The highest temperature yet recorded is 13 ° C ( 55 ° F ) , much warmer
than the South Pole 's record high of only − 12.3 ° C ( 9.9 ° F ) . A similar spike in temperatures occurred on November 15 , 2016 when temperatures hit
freezing . Yet again , February of 2018 featured a storm so powerful that temperatures at Cape Morris Jesup , the world northermost weather station in Greenland
, reached 6.1 ° C ( 43 ° F ) and spent 24 straight hours above freezing .
</item 10>

<item 11>
The Geographic South Pole is at 90°S; longitude is undefined, and all directions point north. Directions use “grid north” along the prime meridian; clockwise is
east, opposite the North Pole. It lies on Antarctica’s windswept plateau, 2,835 m above sea level and about 1,300 km from open sea. Ice is roughly 2,700 m
thick, placing the underlying land near sea level. Because the Sun rises and sets once yearly and time zones
</item 11>

<item 12>
The North Pole has no permanent human population or assigned time zone; expeditions use whichever zone is convenient, often GMT or their departure country’s. It
is warmer than the South Pole because it is at sea level over an ocean that stores heat, rather than on an elevated landmass. Its climate has tundra-like
features, with July and August temperatures just above freezing. Winter temperatures range from about −50 to −13°C, averaging around −31°C.
</item 12>

<item 13>
The South Pole’s high elevation (2,800 m) and continental setting make it colder than the sea-level North Pole; low-angle sunlight is also reflected by snow.
The sun peaks at 23.5° in December: January averages −25.9°C, while midwinter averages −58°C. Station records range from −12.3°C (2011) to −82.8°C (1982);
Vostok is colder. The Pole has a desert climate with near-zero
</item 13>

<item 14>
South Pole
The polar ice sheet is moving at a rate of roughly 10 metres per year in a direction between 37 ° and 40 ° west of grid north , down towards the Weddell Sea .
Therefore , the position of the station and other artificial features relative to the geographic pole gradually shift over time . The Geographic South Pole is
marked by a stake in the ice alongside a small sign ; these are repositioned each year in a ceremony on New Year 's Day to compensate for the movement of the
ice . The sign records the respective dates that Roald Amundsen and Robert F. Scott reached the Pole , followed by a short quotation from each man , and gives
the elevation as `` 9,301 FT . '' . A new marker stake is designed and fabricated each year by staff at the site . Ceremonial South Pole ( edit ) The Ceremonial
South Pole is an area set aside for photo opportunities at the South Pole Station . It is located some meters from the Geographic South Pole , and consists of a
metallic sphere on a short bamboo pole , surrounded by the flags of the original Antarctic Treaty signatory states .
</item 14>

<item 15>
South Pole
The geographic coordinates of the South Pole are usually given simply as 90 ° S , since its longitude is geometrically undefined and irrelevant . When a
longitude is desired , it may be given as 0 ° . At the South Pole , all directions face north . For this reason , directions at the Pole are given relative to
`` grid north '' , which points northwards along the prime meridian . Along tight latitude circles , clockwise is east , and counterclockwise is west , opposite
to the North Pole . The Geographic South Pole is located on the continent of Antarctica ( although this has not been the case for all of Earth 's history
because of continental drift ) . It sits atop a featureless , barren , windswept and icy plateau at an altitude of 2,835 metres ( 9,301 ft ) above sea level ,
and is located about 1,300 km ( 800 mi ) from the nearest open sea at Bay of Whales . The ice is estimated to be about 2,700 metres ( 9,000 ft ) thick at the
Pole , so the land surface under the ice sheet is actually near sea level .
</item 15>

<item 16>
The North Pole is at 90°N in the Arctic Ocean; the South Pole is at 90°S on Antarctica’s high ice plateau. The South Pole is far colder, while Arctic sea ice is
shrinking and warming rapidly. Early North Pole claims by Cook, Peary and Byrd remain disputed; Amundsen first reached the South Pole in 1911, followed by
Scott’s doomed party in 1912. Amundsen–Scott Station has been staffed since 1956
</item 16>

<item 17>
South Pole
South Pole - wikipedia South Pole Jump to : navigation , search This article is about the Geographic South Pole . For other uses , see South Pole (
disambiguation ) . Coordinates : 90 ° S 180 ° E ﻿ / ﻿ 90 ° S 180 ° E ﻿ / - 90 ; 180 The Geographic South Pole . ( The flag used on the flagpole is
interchangeable . ) Image taken by NASA showing Antarctica and the South Pole in 2005 . South Geographic Pole South Magnetic Pole ( 2007 ) South Geomagnetic
Pole ( 2005 ) South Pole of Inaccessibility The South Pole , also known as the Geographic South Pole or Terrestrial South Pole , is one of the two points where
the Earth 's axis of rotation intersects its surface . It is the southernmost point on the surface of the Earth and lies on the opposite side of the Earth from
the North Pole . Situated on the continent of Antarctica , it is the site of the United States Amundsen -- Scott South Pole Station , which was established in
1956 and has been permanently staffed since that year .
</item 17>

<item 18>
South Pole
Centrifugal force from the spin of the planet pulls the atmosphere toward the equator . The South Pole is colder than the North Pole because of the elevation
difference . The North Pole is a few feet from sea level . In midsummer , as the sun reaches its maximum elevation of about 23.5 degrees , high temperatures at
the South Pole in January average at − 25.9 ° C ( − 15 ° F ) . As the six - month `` day '' wears on and the sun gets lower , temperatures drop as well : they
reach − 45 ° C ( − 49 ° F ) around sunset ( late March ) and sunrise ( late September ) . In midwinter , the average temperature remains steady at around − 58 °
C ( − 72 ° F ) .
</item 18>

<item 19>
The South Pole is extremely cold, with monthly daily means falling to about −60°C (−76°F) and a reported low of −82.8°C (−117°F). It receives only about 2.3 mm
(0.09 in) of precipitation annually, though snow falls on roughly 203 days. Annual sunshine totals about 2,698 hours, with none recorded during several
midwinter months.
</item 19>

<item 20>
South Pole
More recent buildings are raised on stilts so that the snow does not build up against the sides of them . ( hide ) Climate data for The South Pole Month Jan Feb
Mar Apr May Jun Jul Aug Sep Oct Nov Dec Year Record high ° C ( ° F ) − 14.4 ( 6.1 ) − 20.6 ( − 5.1 ) − 26.7 ( − 16.1 ) − 27.8 ( − 18 ) − 25.1 ( − 13.2 ) − 28.8
( − 19.8 ) − 33.9 ( − 29 ) − 32.8 ( − 27 ) − 29.3 ( − 20.7 ) − 25.1 ( − 13.2 ) − 18.9 ( − 2 ) − 12.3 ( 9.9 ) − 12.3 ( 9.9 ) Average high ° C ( ° F ) − 26.0 ( −
14.8 ) − 37.9 ( − 36.2 ) − 49.6 ( − 57.3 ) − 53.
</item 20>
=== END ITEM id=f1c2a4d472df5599 ===

=== ITEM id=ac1620b6ad77aebb ===
Gold sentences and facts:
Sentence 0: Driver Seasons Entries Podiums Percentage Michael Schumacher 1991 -- 2006 , 2010 -- 2012 308 155 7001503200000000000 ♠ 50.32 % Lewis Hamilton 2007 -- 2018 211 119 7001564000000000000 ♠ 56.40 % Alain Prost 1980 -- 1991 , 1993 202 106 7001524800000099999 ♠ 52.48 % Sebastian Vettel 2007 -- 2018 202 101 7001500000000000000 ♠ 50.00 % 5 Fernando Alonso 2001 , 2003 -- 2018 296 97 7001327700000000000 ♠ 32.77 % 6 Kimi Räikkönen 2001 -- 2009 , 2012 -- 2018 276 93 7001337000000000000 ♠ 33.70 % 7 Ayrton Senna 1984 -- 1994 162 80 7001493800000000000 ♠ 49.38 % 8 Rubens Barrichello 1993 -- 2011 326 68 7001208600000000000 ♠ 20.86 % 9 David Coulthard 1994 -- 2008 247 62 7001251000000000000 ♠ 25.10 % 10 Nelson Piquet 1978 -- 1991 207 60 7001289900000000000 ♠ 28.99 % Source :
  Fact 0.0: The table lists drivers with their seasons, entries, podiums, and percentage.
  Fact 0.1: Michael Schumacher raced in the seasons 1991 to 2006 and 2010 to 2012.
  Fact 0.2: Michael Schumacher had 308 entries.
  Fact 0.3: Michael Schumacher had 155 podiums.
  Fact 0.4: Michael Schumacher has a percentage of 50.32%.
  Fact 0.5: Lewis Hamilton raced in the seasons 2007 to 2018.
  Fact 0.6: Lewis Hamilton had 211 entries.
  Fact 0.7: Lewis Hamilton had 119 podiums.
  Fact 0.8: Lewis Hamilton has a percentage of 56.40%.
  Fact 0.9: Alain Prost raced in the seasons 1980 to 1991 and 1993.
  Fact 0.10: Alain Prost had 202 entries.
  Fact 0.11: Alain Prost had 106 podiums.
  Fact 0.12: Alain Prost has a percentage of 52.48%.
  Fact 0.13: Sebastian Vettel raced in the seasons 2007 to 2018.
  Fact 0.14: Sebastian Vettel had 202 entries.
  Fact 0.15: Sebastian Vettel had 101 podiums.
  Fact 0.16: Sebastian Vettel has a percentage of 50.00%.
  Fact 0.17: Fernando Alonso is ranked 5th in the table.
  Fact 0.18: Fernando Alonso raced in the seasons 2001 and 2003 to 2018.
  Fact 0.19: Fernando Alonso had 296 entries.
  Fact 0.20: Fernando Alonso had 97 podiums.
  Fact 0.21: Fernando Alonso has a percentage of 32.77%.
  Fact 0.22: Kimi Räikkönen is ranked 6th in the table.
  Fact 0.23: Kimi Räikkönen raced in the seasons 2001 to 2009 and 2012 to 2018.
  Fact 0.24: Kimi Räikkönen had 276 entries.
  Fact 0.25: Kimi Räikkönen had 93 podiums.
  Fact 0.26: Kimi Räikkönen has a percentage of 33.70%.
  Fact 0.27: Ayrton Senna is ranked 7th in the table.
  Fact 0.28: Ayrton Senna raced in the seasons 1984 to 1994.
  Fact 0.29: Ayrton Senna had 162 entries.
  Fact 0.30: Ayrton Senna had 80 podiums.
  Fact 0.31: Ayrton Senna has a percentage of 49.38%.
  Fact 0.32: Rubens Barrichello is ranked 8th in the table.
  Fact 0.33: Rubens Barrichello raced in the seasons 1993 to 2011.
  Fact 0.34: Rubens Barrichello had 326 entries.
  Fact 0.35: Rubens Barrichello had 68 podiums.
  Fact 0.36: Rubens Barrichello has a percentage of 20.86%.
  Fact 0.37: David Coulthard is ranked 9th in the table.
  Fact 0.38: David Coulthard raced in the seasons 1994 to 2008.
  Fact 0.39: David Coulthard had 247 entries.
  Fact 0.40: David Coulthard had 62 podiums.
  Fact 0.41: David Coulthard has a percentage of 25.10%.
  Fact 0.42: Nelson Piquet is ranked 10th in the table.
  Fact 0.43: Nelson Piquet raced in the seasons 1978 to 1991.
  Fact 0.44: Nelson Piquet had 207 entries.
  Fact 0.45: Nelson Piquet had 60 podiums.
  Fact 0.46: Nelson Piquet has a percentage of 28.99%.
  Fact 0.47: The table ends with a 'Source' label that has no source given.

Retrieved items:
<item 1>
List of Formula One driver records
1963 Dutch Grand Prix , 1963 French Grand Prix , 1963 Mexican Grand Prix , 1964 British Grand Prix , 1965 South African Grand Prix , 1965 French Grand Prix ,
1965 German Grand Prix Alberto Ascari 5 1952 French Grand Prix , 1952 German Grand Prix , 1952 Dutch Grand Prix , 1953 Argentine Grand Prix , 1953 British Grand
Prix Michael Schumacher 1994 Monaco Grand Prix , 1994 Canadian Grand Prix , 2002 Spanish Grand Prix , 2004 Australian Grand Prix , 2004 Hungarian Grand Prix
Lewis Hamilton 2014 Malaysian Grand Prix , 2015 Italian Grand Prix , 2017 Chinese Grand Prix , 2017 Canadian Grand Prix , 2017 British Grand Prix 5 Jackie
Stewart 1969 French Grand Prix , 1971 Monaco Grand Prix , 1971 French Grand Prix , 1972 United States Grand Prix Ayrton Senna 1985 Portuguese Grand Prix , 1989
Spanish Grand Prix , 1990 Monaco Grand Prix , 1990 Italian Grand Prix Nigel Mansell 1991 British Grand Prix , 1992 South African Grand Prix ,
</item 1>

<item 2>
List of Formula One driver records
( edit ) ( only the first podium finish for each driver is listed ) Driver Age Place Race Max Verstappen 18 years , 228 days 1st 2016 Spanish Grand Prix Lance
Stroll 18 years , 239 days 3rd 2017 Azerbaijan Grand Prix Sebastian Vettel 21 years , 73 days 1st 2008 Italian Grand Prix Daniil Kvyat 21 years , 91 days 2nd
2015 Hungarian Grand Prix 5 Kevin Magnussen 21 years , 162 days 2nd 2014 Australian Grand Prix 6 Fernando Alonso 21 years , 237 days 3rd 2003 Malaysian Grand
Prix 7 Robert Kubica 21 years , 278 days 3rd 2006 Italian Grand Prix 8 Ralf Schumacher 21 years , 287 days 3rd 1997 Argentine Grand Prix 9 Elio de Angelis 21
years , 307 days 2nd 1980 Brazilian Grand Prix 10 Bruce McLaren 21 years ,
</item 2>

<item 3>
List of Formula One driver records
120 days 3rd 1953 Italian Grand Prix 10 Jack Brabham 44 years , 107 days 2nd 1970 British Grand Prix Source : Most career starts without a podium ( edit )
Driver Seasons Entries Starts Best result Nico Hülkenberg 2010 , 2012 -- 2018 140 138 4th Adrian Sutil 2007 -- 2011 , 2013 -- 2014 128 128 4th Pierluigi Martini
1984 -- 1985 , 1988 -- 1995 124 119 4th Philippe Alliot 1984 -- 1990 , 1993 -- 1994 116 109 5th 5 Pedro Diniz 1995 -- 2000 99 98 5th 6 Ukyo Katayama 1992 --
1997 97 95 5th 7 Jonathan Palmer 1983 -- 1989 88 83 4th 8 Marc Surer 1979 -- 1986 82 4th 9 Vitantonio Liuzzi 2005 -- 2007 , 2009 --
</item 3>

<item 4>
List of Formula One driver records
Piquet 1987 Monaco -- 1987 Portuguese Michael Schumacher 2000 -- 2001 2000 Hungarian -- 2001 Brazilian 2004 European -- 2004 Italian Lewis Hamilton 2007 2007
Australian -- 2007 British Nico Rosberg 2015 2015 Australian -- 2015 British 2016 2016 Belgian -- 2016 Abu Dhabi Source : Most consecutive podium finishes from
first race of season ( edit ) Driver Season Consecutive podium finishes Podiums Michael Schumacher 2002 Australian -- Japanese 17 Fernando Alonso 2006 Bahrain
-- Canadian 9 Lewis Hamilton 2007 Australian -- British 2015 Australian -- British Sebastian Vettel 2011 Australian -- British Nico Rosberg 2015 Australian --
British 7 Nico Rosberg 2014 Australian -- Austrian 8 8 Niki Lauda 1976 Brazilian -- Swedish 7 Alain Prost 1988 Brazilian -- French Michael Schumacher 1994
Brazilian -- French Jenson Button 2009 Australian -- Turkish Source needed Youngest Drivers to score a podium finish ( edit ) ( only the first podium finish for
each driver is listed ) Driver Age Place Race Max
</item 4>

<item 5>
List of Formula One driver records
17 17 Sebastian Vettel 2011 19 Lewis Hamilton 2015 2016 21 5 Sebastian Vettel 2013 19 16 Lewis Hamilton 2014 Nico Rosberg 2016 21 8 Michael Schumacher 18 15
Fernando Alonso 2005 19 Nico Rosberg 2014 2015 Source needed Most consecutive podium finishes ( edit ) Driver Season Consecutive podium finishes Podiums Michael
Schumacher 2001 -- 2002 2001 United States -- 2002 Japanese 19 Lewis Hamilton 2014 -- 2015 2014 Italian -- 2015 British 16 Fernando Alonso 2005 -- 2006 2005
Turkish -- 2006 Canadian 15 Sebastian Vettel 2010 -- 2011 2010 Brazilian -- 2011 British 11 2013 2013 German -- 2013 Brazilian 6 Jim Clark 1963 1963 Belgian --
1963 South African 9 Niki Lauda 1975 -- 1976 1975 Italian -- 1976 Swedish Nelson Piquet 1987 Monaco -- 1987 Portuguese Michael Schumacher 2000 --
</item 5>

<item 6>
List of Formula One driver records
Mika Häkkinen , Eddie Irvine and Patrick Depailler Most races before first podium 91 Martin Brundle Most second places 43 Michael Schumacher Most third places
39 Kimi Räikkönen Pole position Most pole positions in a debut season 6 Lewis Hamilton ( 2007 ) Fewest pole positions scored in a Championship - winning season
0 Denny Hulme ( 1967 ) Niki Lauda ( 1984 ) Pole positions at most different Grands Prix 23 Lewis Hamilton Pole positions at most different circuits 26 Lewis
Hamilton Longest time between successive pole positions 3,262 days Kimi Räikkönen ( 2008 French Grand Prix -- 2017 Monaco Grand Prix ) Most races before first
pole position 131 Mark Webber Most pole positions without a victory 5 Chris Amon Laps in the lead Most laps led in a season 739 Sebastian Vettel ( 2011 )
Highest percentage of laps led in a season 71.
</item 6>

<item 7>
List of Formula One driver records
1953 Indianapolis 500 Tony Brooks 1957 British Grand Prix 9 4th race Bob Sweikert 1955 Indianapolis 500 Jacques Villeneuve 1996 European Grand Prix Source :
Most races before first win ( edit ) Start Driver Race 130th race Mark Webber 2009 German Grand Prix 123rd race Rubens Barrichello 2000 German Grand Prix 119th
race Jarno Trulli 2004 Monaco Grand Prix 113th race Jenson Button 2006 Hungarian Grand Prix 5 111th race Nico Rosberg 2012 Chinese Grand Prix 6 110th race
Giancarlo Fisichella 2003 Brazilian Grand Prix 7 96th race Mika Häkkinen 1997 European Grand Prix 8 95th race Thierry Boutsen 1989 Canadian Grand Prix 9 91st
race Jean Alesi 1995 Canadian Grand Prix 10 82nd race Eddie Irvine 1999 Australian Grand Prix Valtteri Bottas 2017 Russian Grand Prix Sources : Most races
without a win ( edit ) Driver Entries Starts Best result Andrea de Cesaris 214 208 2nd Nick
</item 7>

<item 8>
List of Formula One driver records
43 days 1959 United States Grand Prix 10 Jacques Laffite 41 years , 319 days 1985 European Grand Prix Source : Podium finishes ( edit ) Total podium finishes (
edit ) Driver Seasons Entries Podiums Percentage Michael Schumacher 1991 -- 2006 , 2010 -- 2012 308 155 7001503200000000000 ♠ 50.32 % Lewis Hamilton 2007 --
2018 211 119 7001564000000000000 ♠ 56.40 % Alain Prost 1980 -- 1991 , 1993 202 106 7001524800000099999 ♠ 52.48 % Sebastian Vettel 2007 -- 2018 202 101
7001500000000000000 ♠ 50.00 % 5 Fernando Alonso 2001 , 2003 -- 2018 296 97 7001327700000000000 ♠ 32.77 % 6 Kimi Räikkönen 2001 -- 2009 ,
</item 8>

<item 9>
List of Formula One driver records
2009 -- 2011 81 80 6th 10 Marcus Ericsson 2014 -- 2018 79 79 8th Source : Most career podiums without a win ( edit ) Driver Entries Starts Podiums Nick Heidfeld
185 183 13 Stefan Johansson 103 79 12 Chris Amon 108 97 11 Romain Grosjean 127 125 10 5 Martin Brundle 165 158 9 Eddie Cheever 143 132 Jean Behra 53 52 8 Luigi
Villoresi 34 31 8 9 Sergio Pérez 140 137 7 10 Andrea de Cesaris 214 208 5 Source : Most career podiums without a World Championship ( edit ) Driver Seasons
Starts Wins Podiums Rubens Barrichello 1993 -- 2011 326 11 68 David Coulthard 1994 -- 2008 247 13 62 Gerhard Berger 1984 -- 1997 210 10 48 Carlos Reutemann 1972
-- 1982 146 12 45 5 Mark Webber 2002
</item 9>

<item 10>
List of Formula One driver records
3 days Max Verstappen ( 2014 Japanese Grand Prix ) Finishes Most classified finishes 244 Jenson Button Most race finishes 235 Michael Schumacher Most
consecutive classified finishes 41 Nick Heidfeld ( 2007 French Grand Prix -- 2009 Italian Grand Prix ) Most consecutive race finishes 33 Nick Heidfeld ( 2007
Chinese Grand Prix -- 2009 Italian Grand Prix ) Most consecutive finishes from start of career 27 Esteban Ocon ( 2016 Belgian Grand Prix -- 2017 Mexican Grand
Prix ) Most retirements 148 Andrea de Cesaris Most consecutive retirements 22 ( 18 DNF ) Andrea de Cesaris Most retirements in a season 16 ( 14 DNF ) Andrea de
Cesaris ( from 16 races in 1987 ) Longest time between first and last points finishes 7,749 days Michael Schumacher ( 1991 Italian Grand Prix -- 2012 Brazilian
Grand Prix ) Longest time between successive points finishes 2,
</item 10>

<item 11>
List of Formula One driver records
Most career points without being World Champion ( edit ) Driver Points Best WDC finish Felipe Massa 1167 2nd in 2008 Mark Webber 1047.5 3rd in 2010 , 2011 and
2013 Daniel Ricciardo 853 3rd in 2014 and 2016 Valtteri Bottas 756 3rd in 2017 5 Rubens Barrichello 658 2nd in 2002 and 2004 6 David Coulthard 535 2nd in 2001 7
Sergio Pérez 467 7th in 2016 and 2017 8 Max Verstappen 439 5th in 2016 9 Nico Hülkenberg 427 9th in 2014 and 2016 10 Gerhard Berger 385 3rd in 1988 and 1994
Source needed World Champions with fewest career points ( edit ) Driver Points World Champion year ( s ) Phil Hill 98 1961 Jochen Rindt 109 1970 Nino Farina
127.33 1950 Mike Hawthorn 127.
</item 11>

<item 12>
Melbourne Cup
Bart Cummings , regarded as the best Australian horse trainer of all time , went on to win 12 Melbourne Cups to 2008 . Martini - Henry , the 1883 Melbourne Cup
winner In 1883 , the hardy New Zealand bred , Martini - Henry won the VRC Derby , the Melbourne Cup and on the following Monday retained his undefeated record
by winning Mares ' Produce Stakes . Phar Lap winning the Melbourne Cup Race from Second Wind and Shadow King on 5 November 1930 . Phar Lap , the most famous
horse in the world of his day , won the 1930 Melbourne Cup at 11 / 8 odds on , the shortest priced favourite in the history of the race . He had to be hidden
away at Geelong before the race after an attempt was made to shoot him and only emerged an hour before the race time of the Cup . Phar Lap also competed in 1929
and 1931 , but came 3rd and 8th respectively , despite heavy favouritism in both years . There are a few legends of the first Aboriginal jockey to ride a
Melbourne Cup .
</item 12>

<item 13>
List of Formula One driver records
2004 -- 2017 269 11 41 7 Riccardo Patrese 1977 -- 1993 256 6 37 8 Jacques Laffite 1974 -- 1986 176 6 32 Jean Alesi 1989 -- 2001 201 10 Juan Pablo Montoya 2001
-- 2006 94 7 30 Source : Most races before scoring a podium finish ( edit ) Entry Driver Race 91st race Martin Brundle 1992 French Grand Prix 73rd race Mika
Salo 1999 German Grand Prix 68th race Jenson Button 2004 Malaysian Grand Prix 67th race Johnny Herbert 1995 Spanish Grand Prix Pedro de la Rosa 2006 Hungarian
Grand Prix 6 60th race Gianni Morbidelli 1995 Australian Grand Prix 7 57th race Felipe Massa 2006 European Grand Prix 8 56th race Mark Webber 2005 Monaco Grand
Prix 9 55th race Kamui Kobayashi 2012 Japanese Grand Prix Daniel Ricciardo 2014 Spanish Grand Prix Source : Points ( edit ) Throughout the history of the World
Championship ,
</item 13>

<item 14>
List of Formula One driver records
Most races without a pole position ( edit ) Driver Entries Starts Best grid position Johnny Herbert 165 161 4th Martin Brundle 158 3rd Derek Warwick 162 147 3rd
Olivier Panis 158 157 3rd 5 Eddie Irvine 148 147 2nd 6 Eddie Cheever 143 132 2nd 7 Sergio Pérez 140 137 4th 8 Adrian Sutil 128 128 2nd 9 Romain Grosjean 127 125
2nd 10 Pierluigi Martini 124 119 2nd Source : Fastest laps ( edit ) Total fastest laps ( edit ) Main article : List of Formula One drivers who set a fastest lap
Driver Fastest laps Starts Percentage Michael Schumacher 77 306 7001251600000000000 ♠ 25.16 % Kimi Räikkönen 45 274 7001164200000000000 ♠ 16.42 % Alain Prost 41
199 7001206000000000000 ♠ 20.
</item 14>

<item 15>
List of Formula One driver records
StatsF1.com . Retrieved 13 November 2016 . ^ Jump up to : `` Most wins & podiums for same team '' . StatsF1.com . Jump up ^ `` Most wins different constructors
'' . StatsF1.com . Retrieved 12 May 2015 . Jump up ^ `` Least wins in World Championship winning year '' . StatsF1.com . Retrieved 27 May 2015 . Jump up ^ ``
Most grand prix without podium '' . StatsF1.com . Retrieved 27 May 2015 . Jump up ^ `` Least career wins by World Champion '' . StatsF1.com . Retrieved 27 May
2015 . Jump up ^ `` The 2016 season in numbers '' . Formula1.com. 16 December 2016 . Retrieved 14 February 2018 . Jump up ^ `` Grands Prix before podium '' .
StatsF1.com . Retrieved 21 September 2017 . Jump up ^ `` Most 2nd places '' . StatsF1.com . Retrieved 26 August 2015 .
</item 15>

<item 16>
Melbourne Cup
2003 -- The first Melbourne Cup Tour was conducted around Australia , and the biggest crowd , of 122,736 , is recorded at Flemington . 2005 -- Makybe Diva
became the only horse so far to win the Melbourne Cup three times . 2008 -- The `` Cup King '' , Bart Cummings , took his 12th win in the Melbourne Cup with
Viewed 2010 - 150th anniversary . Americain becomes the first French - trained horse to win the race , and Gerald Mosse the first French jockey . 2011 - French
based horse Dunaden wins from Red Cadeaux in the closest finish ever . 2012 - The first seven finishers in the race were bred in Ireland . 2013 - Trainer Gai
Waterhouse became the first Australian female trainer to train the winner of the race when Fiorente won . Her father , legendary trainer Tommy J. Smith was also
a Melbourne Cup Winning trainer ( Toparoa in 1955 and Just A Dash in 1981 ) . 2014 - Two horses die due to racing in the 2014 Melbourne Cup .
</item 16>

<item 17>
List of Formula One driver records
Pastor Maldonado ( 2012 Spanish Grand Prix ) , Mark Webber ( 2012 Monaco Grand Prix ) , Lewis Hamilton ( 2012 Canadian Grand Prix ) Fewest race wins in World
Championship winning year Mike Hawthorn ( 1958 ) Keke Rosberg ( 1982 ) World Champion with fewest career wins Mike Hawthorn , Phil Hill Most race wins in one
season without becoming World Champion 10 Lewis Hamilton ( 2016 ) Podiums Highest percentage of podium finishes in one season 100 Michael Schumacher , 17 podium
finishes out of 17 races in 2002 Most podiums for the same team 116 Michael Schumacher ( Ferrari ) Longest time between successive podium finishes 2,870 days
Alexander Wurz ( 1997 British Grand Prix -- 2005 San Marino Grand Prix ) Most consecutive podium finishes ( starting from debut ) 9 Lewis Hamilton ( 2007
Australian Grand Prix -- 2007 British Grand Prix ) Most podium finishes before a victory 15 Jean Alesi , Mika Häkkinen ,
</item 17>

<item 18>
List of Formula One driver records
56 % 5 Alain Prost 1980 -- 1991 , 1993 202 106 7001524800000099999 ♠ 52.48 % 6 Alberto Ascari 1950 -- 1955 33 17 7001515200000000000 ♠ 51.52 % 7 Michael
Schumacher 1991 -- 2006 , 2010 -- 2012 308 155 7001503200000000000 ♠ 50.32 % 8 Sebastian Vettel 2007 -- 2018 202 101 7001500000000000000 ♠ 50.00 % 9 Ayrton
Senna 1984 -- 1994 162 80 7001493800000000000 ♠ 49.38 % 10 Jim Clark 1960 -- 1968 73 32 7001438400000000000 ♠ 43.84 % Source : Most podium finishes in a season
( edit ) Driver Season Entries Podiums Michael Schumacher 2002 17 17 Sebastian Vettel 2011 19 Lewis Hamilton 2015 2016
</item 18>

<item 19>
List of Formula One driver records
ESPNF1 . Retrieved 9 January 2014 . Jump up ^ `` Most grand prix without pole '' . StatsF1.com . Retrieved 31 July 2017 . ^ Jump up to : `` Statistics Drivers
-- Fastests laps -- By age '' . StatsF1.com . Retrieved 2018 - 04 - 09 . ^ Jump up to : `` Podiums by number '' . StatsF1.com. 9 April 2017 . Retrieved 10 April
2017 . Jump up ^ `` Most consecutive podium finishes '' . StatsF1.com . Retrieved 10 May 2015 . Jump up ^ `` Grands Prix -- without podium '' . StatsF1.com. 23
July 2016 . Retrieved 23 July 2016 . Jump up ^ Collantine , Keith ( 11 April 2011 ) . `` Heidfeld sets record for most podiums without a win '' . F1 Fanatic .
Retrieved 10 January 2014 . Jump up ^ `` Top 100 F1 Drivers '' .
</item 19>

<item 20>
List of Formula One driver records
positions Youngest Oldest Most races without Fastest laps Total Percentage In one season Highest percentage in one season Youngest Oldest Most at the same GP
Podium finishes Total Percentage In one season Consecutive Consecutive from first race of season Youngest Oldest Most career starts without a podium Most career
podiums without a win Most career podiums without a World Championship Most races before scoring a podium finish Points Career points Total races finished in
the points Consecutive races finished in the points Highest average points per race started Highest percentage of races finished in the points Most in one
season Youngest Oldest Most points without a win Most without being World Champion World Champions with fewest career points Most races before scoring points
Most races without scoring points Race leaders Every lap , total For at least one lap , total Youngest Most laps Longest distance Most laps without a win Most
consecutive laps in the lead Multiple driver records Pole and win in same race Most wins from pole position in a season Pole , win and fastest lap in same race
Pole , win , fastest lap ,
</item 20>
=== END ITEM id=ac1620b6ad77aebb ===
