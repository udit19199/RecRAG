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

=== ITEM id=b671c58135e5c3b7 ===
Gold sentences and facts:
Sentence 0:  Her favorite events are 800 metres and 1500 metres.
  Fact 0.0: This person's favorite events are the 800 metres.
  Fact 0.1: This person's favorite events are the 1500 metres.
Sentence 1:  The distance has been contested at the Summer Olympics since 1896 and the World Championships in Athletics since 1983.
  Fact 1.0: The distance has been contested at the Summer Olympics since 1896.
  Fact 1.1: The distance has been contested at the World Championships in Athletics since 1983.

Retrieved items:
<item 1>
Equatorial Guinea at the 2016 Summer Olympics
Equatorial Guinea competed at the 2016 Summer Olympics in Rio de Janeiro, Brazil, which was held from 5 to 21 August 2016.

 The country's participation at Rio marked its ninth appearance in the Summer Olympics since its début in the 1984 Summer Olympics.

 The delegation included two track and field athletes, Benjamin Enzema and Reïna-Flor Okori who both qualified for the Games through wildcard places since their
fastest times did not meet the required qualification standards, Okori was selected as the flag bearer for the opening and closing ceremonies.

 Enzema did not advance beyond the qualification round for the men's 800 metres event and Okori was unable to start the women's 100 metre hurdles contest.
</item 1>

<item 2>
Evelyn Adiru
Evelyn Adiru (born 25 May 1964) is a former Ugandan middle-distance runner who specialised in 800 metres, and 1500 metres events.

 She won gold medal in 800 metres at the 1982 African Championships in Athletics in Cairo.

 She also competed for Uganda in the 1984 Summer Olympics in the same event, but did not progress to the finals.
</item 2>

<item 3>
Mary Chemweno
Mary Chemweno Koskei is a former Kenyan middle distance runner who specialised in 400 m, 800 m and 1500 m events.

 She won the gold medal in the inaugural 1979 African Championships in 800 metres, and another gold medal six years later in 1500 metres at the 1985 edition.

 She is also a three-time Kenyan national champion, having won both the 400 and 800 metres events in 1981 as well as the 800 m event again in 1986.

 Mid-career, in the early 1980s, she married long-distance runner Kipsubai Koskei.
</item 3>

<item 4>
10,000 metres
The 10,000 metres or 10,000-meter run is a common long-distance track running event.

 The event is part of the athletics programme at the Olympic Games and the World Championships in Athletics and is common at championship level events.

 The race consists of 25 laps around an Olympic-sized track.

 It is less commonly held at track and field meetings, due to its duration.

 The 10,000 metres track race is usually distinguished from its road running counterpart, the 10K run, by its reference to the distance in metres rather than
kilometres.
</item 4>

<item 5>
Snowboarding at the Winter Olympics
Snowboarding is a sport at the Winter Olympic Games.

 It was first included in the 1998 Winter Olympics in Nagano, Japan.

 Snowboarding was one of five new sports or disciplines added to the Winter Olympic program between 1992 and 2002, and was the only one not to have been a
previous medal or demonstration event.

 In 1998, four events, two for men and two for women, were held in two specialities: the giant slalom, a downhill event similar to giant slalom skiing; and the
half-pipe, in which competitors perform tricks while going from one side of a semi-circular ditch to the other.

 Canadian Ross Rebagliati won the men's giant slalom and became the first athlete to win a gold medal in snowboarding.

 Rebagliati was briefly stripped of his medal by the International Olympic Committee (IOC) after testing positive for marijuana.

 However, the IOC's decision was reverted following an appeal from the Canadian Olympic Association.

 For the 2002 Winter Olympics, giant slalom was expanded to add head-to-head racing and was renamed parallel giant slalom.
</item 5>

<item 6>
K. M. Binu
Kalayathumkuzhi Mathews Binu (born 20 December 1980) is an Indian track and field athlete from Kerala who specializes in 400 metres and 800 metres.

 He holds the current 400 metres national record of 45.48 s set at the 2004 Athens Olympics on 20 August 2004.

 He broke the 44-year-old Olympics mark (by an Indian) held by Milkha Singh who set an Indian National Record with a timing of 45.73 s at the 1960 Rome
Olympics.

 He and his elder sister K. M. Beenamol made history when they became the first Indian siblings to win medals in a major international competition.

 They won medals at the Busan Asian Games (2002).

 While Binu won the men's 800 metres silver, his sister won the gold medal in the women's event.

 Binu received the Arjuna Award for the year 2006 for his achievements in the Indian athletics.
</item 6>

<item 7>
Snowboarding at the Winter Olympics
In 2006, a third event, the snowboard cross, was held for the first time.

 In this event, competitors race against each other down a course with jumps, beams and other obstacles.

 On July 11, 2011, the International Olympic Committee's Executive Board approved the addition of Ski and Snowboard Slopestyle to the Winter Olympics roster of
events, effective in 2014.

 The decision was announced via press conference from the IOC's meeting in Durban, South Africa.

 A fifth event, parallel slalom, was added be in 2014.
</item 7>

<item 8>
Siegmar Ohlemann
Siegmar ("Sig") Ohlemann (born May 11, 1938) is a retired middle distance runner, who represented Canada in three events (800 metres, 4 × 100 metres and 4 × 400
metres) at the 1960 Summer Olympics in Rome, Italy.

 He claimed the silver medal in 800 metres at the 1963 Pan American Games in Brazil, behind fellow Canadian Don Bertoia.
</item 8>

<item 9>
Maryna Arzamasova
Maryna Aliaksandrauna Arzamasova (née Katowich, Belarusian: Марына Аляксандраўна Арзамасава (Катовіч) , Russian: Марина Александровна Арзамасова ; born 17
December 1987) is a Belarusian middle-distance runner.

 At the 2012 Summer Olympics, she competed in the Women's 800 metres.

 She won a bronze medal at the 2013 European Athletics Indoor Championships in the 800 metres.

 In August 2014, Arzamasova won 2014 European Athletics Championships in the 800 metres in a European leading time of 1:58.15.

 One year later she became world champion in the 800 metres at the 2015 World Championships in Athletics in Beijing.
</item 9>

<item 10>
John Lindsay (Paralympian)
John Lindsay, OAM (born 29 January 1970) is an Australian Paralympic athlete from Melbourne.

 He competed in the 1988 Seoul games in distances ranging from 100 m to 800 m, but did not win any medals.

 At the 1992 Barcelona Games, he won a gold medal in the Men's 200 m TW3 event, for which he received a Medal of the Order of Australia, a silver medal in the
Men's 100 m TW3 event and a bronze medal in the Men's 400 m TW3 event.

 That year, he had a Victorian Institute of Sport scholarship.
</item 10>

<item 11>
Sanna Abubkheet
Sanna Abubkheet (Arabic: سناء أبو بخيت‎ ‎ ; born December 7, 1984 in Deir al-Balah) is a retired female Palestinian middle-distance runner, who specialized in
the 800 metres.

 Abubkheet qualified for the Palestinian squad in the women's 800 metres at the 2004 Summer Olympics in Athens by receiving a wild card entry slot from IAAF.

 Running against seven other athletes in heat three, Abubkheet crossed the finish line by more than half a minute behind leader and top medal favorite Kelly
Holmes of Great Britain with a seventh-place time in 2:32.10.

 Abubkheet failed to advance into the semifinals as she placed farther from two automatic slots for the next round and ranked no. 42 overall in the prelims.

 Building a historic milestone as the first female athlete from Gaza Strip to compete at the Olympics, Abubkheet was appointed by the Palestine Olympic
Committee to carry the nation's flag in the opening ceremony.
</item 11>

<item 12>
John Lindsay (Paralympian)
That year, he had a Victorian Institute of Sport scholarship.

 He was also working as a fitness instructor in 1992, held world records in the 100 m and 200 m events, and was ranked 6th in the world in the 400 m.

 He won a gold medal in the men's athletics 100 m T52 event at the 1996 Summer Paralympics with a time of 15.22, a silver medal in the 200 m T52 event with a
time of 27.38, and a bronze medal in the 400 m T52 event with a time of 52.93.

 At the 2000 Sydney Games, he won a gold medal in the Men's 100 m T53 event, a silver medal as part of the Men's 4x100 m Relay T54 team, and a bronze medal in
the Men's 200 m T53 event; he was also part of the Men's 4x400 m Relay T54 team, which was the only one to qualify in its heat, but it did not make it to the
finals.
</item 12>

<item 13>
Athletics at the 2002 Asian Games
Athletics was contested from October 7 to October 14 at the 2002 Asian Games in Busan Asiad Main Stadium, Busan, South Korea.

 A total of 460 athletes (comprising 281 men and 179 women) from 39 nations took part in the competition.

 Afghanistan, Bhutan, Brunei, Laos and Maldives were the only nations without a representative in the events.
</item 13>

<item 14>
European 10,000m Cup
The European 10,000m Cup is an annual 10,000 metres race for European athletes which was first held in 1997.

 The competition is organised by the European Athletics Association and first began as the European 10000 Metres Challenge after the event was removed from the
European Cup programme.

 The competition has roots in the Iberian 10,000 metres Championships – a competition between Spanish and Portuguese athletes that was held between 1991 and
1996 – and the first five editions of the European 10000 Metres Challenge were held in the Iberian Peninsula.

 The event was first held under its current title in 2005.
</item 14>

<item 15>
Caster Semenya
Mokgadi Caster Semenya Bronze OIB (born 7 January 1991) is a South African middle-distance runner and 2016 Olympic gold medallist.

 Semenya won gold in the women's 800 metres at the 2009 World Championships with a time of 1:55.45 and at the 2017 World Championships in her new personal best,
1:55.16.

 Semenya also won silver medals at the 2011 World Championships and the 2012 Summer Olympics, both in the 800 metres.

 She was the winner of the gold medal in the 800 metre event at the 2016 Summer Olympics.
</item 15>

<item 16>
Brian MacLaren
Brian MacLaren (born 21 December 1943) is a Canadian sprinter.

 He competed in the men's 400 metres at the 1972 Summer Olympics.

 He finished second in the 1967 Pan American Games 4 × 400 metres relay (with Bill Crothers, Ross MacKenzie, and Robert McLaren) and third in the 1967 Pan
American Games 800 metres.

 He won a silver medal in the 1966 British Empire and Commonwealth Games 4 x 440 yards relay with Don Domansky, Ross MacKenzie and Bill Crothers.
</item 16>

<item 17>
Sinimole Paulose
Sinimol Paulose (born 24 June 1983) is an Indian middle distance runner.

 Her favorite events are 800 metres and 1500 metres.

 In 2009, she received Arjuna Award for her contribution to the Indian athletics.

 Sinimol was born in Piravom in Ernakulam district of Kerala state.

 She represented India at Beijing Olympics.
</item 17>

<item 18>
Ross MacKenzie (athlete)
Ross MacKenzie (born 18 July 1946) is a Canadian sprinter.

 He competed in the men's 400 metres at the 1968 Summer Olympics.

 He finished second in the 1967 Pan American Games 4 × 400 metres relay (with Brian MacLaren, Bill Crothers, and Robert McLaren).

 MacKenzie also finished fifth in the 1967 Pan American Games 400 metres.

 He won a silver medal in the 1966 British Empire and Commonwealth Games 4 x 440 yards relay with Don Domansky, Brian MacLaren and Bill Crothers.
</item 18>

<item 19>
1500 metres
The 1500 metres or 1,500-metre run (typically pronounced 'fifteen-hundred metres') is the foremost middle distance track event in athletics.

 The distance has been contested at the Summer Olympics since 1896 and the World Championships in Athletics since 1983.

 It is equivalent to 1.5 kilometers or approximately ⁄  miles.
</item 19>

<item 20>
Louis Smith (gymnast)
Louis Antoine Smith, MBE (born 22 April 1989) is a British artistic gymnast.

 He received a bronze medal and a silver medal on the pommel horse at the 2008 Beijing Olympics and the 2012 London Olympics respectively, with the former
marking the first time a British gymnast had placed in an Olympic event since 1928.

 He followed this up with a second consecutive silver medal on the pommel horse at the 2016 Rio Olympics, finishing behind teammate Max Whitlock.

 Smith was part of the Great Britain team that took the bronze in the men's artistic team all-around at the 2012 London Olympics.

 He is the only British gymnast to win Olympic medals in three separate Games.

 In 2015 he became the European champion on Pommel Horse.
</item 20>
=== END ITEM id=b671c58135e5c3b7 ===

=== ITEM id=1773499a94bb6f63 ===
Gold sentences and facts:
Sentence 0: Subjects are all taken on the same level - there is no higher or standard grade as in the past . There are three pass levels , each with different pass requirements. First is a pass with Higher certificate , one must obtain 40 % in home language , 40 % in two other subjects and must obtain 30 % in three other subjects . A learner who passed matric with higher certificate level , can not enroll for a University Degree nor a Diploma at an institute of higher learning . The mean mark in any subject is usually about 55 . Only a small proportion of candidates score an ' A ' in any subject ( from as little as 2 % to a maximum of about 10 % in subjects taken by highly select groups . ) A further 8 -- 15 % are likely to gain a ' B ' and about 20 -- 25 % achieve a ' C ' grade . The National Senior Certificate is a group certificate and records an aggregate mark .
  Fact 0.0: All subjects are taken on the same level, and there is no higher or standard grade as in the past.
  Fact 0.1: There are three pass levels, each with different pass requirements.
  Fact 0.2: The first pass level is a pass with Higher certificate.
  Fact 0.3: To pass with Higher certificate, a learner must obtain 40% in home language, 40% in two other subjects, and 30% in three other subjects.
  Fact 0.4: A learner who passed matric with Higher certificate level cannot enroll for a University Degree.
  Fact 0.5: A learner who passed matric with Higher certificate level cannot enroll for a Diploma at an institute of higher learning.
  Fact 0.6: The mean mark in any subject is usually about 55.
  Fact 0.7: Only a small proportion of candidates score an 'A' in any subject, from as little as 2% to a maximum of about 10% in subjects taken by highly select groups.
  Fact 0.8: A further 8 to 15% of candidates are likely to gain a 'B' in a subject.
  Fact 0.9: About 20 to 25% of candidates achieve a 'C' grade.
  Fact 0.10: The National Senior Certificate is a group certificate.
  Fact 0.11: The National Senior Certificate records an aggregate mark.

Retrieved items:
<item 1>
National Senior Certificate
Life Orientation is a broad - learning subject that covers non-academic skills needed in everyday life . Life Orientation is examined , marked and moderated
internally and comprises the following sections : World of Work , helping learners find guidance in their choice of career and prepare them for the working
world Health Education , this sections includes sex education , HIV / Aids talks , pregnancy , etc . Physical Education , involves physical exercise and
training , it is done on a separate basis but eventually forms part of the Life Orientation mark Religious Education , each South African school decides which
religion to adhere to ( as according to the South African schools act ) , learners may be exempted from these classes . In practice this means that learners may
be exempted from , example , the Bible Studies class , but are compelled to attend the Religious Studies class ( which deals with all religions as a study ) .
Citizenship and Responsibility , this section teaches learners about their rights and their duties as citizens .
</item 1>

<item 2>
National Senior Certificate
Matric results are usually out of 400 marks . Level system ( 1 to 7 ) ( edit ) Level 7 : 80 - 100 % ( Outstanding achievement ) Level 6 : 70 - 79 % (
Meritorious achievement ) Level 5 : 60 - 69 % ( Substantial achievement ) Level 4 : 50 - 59 % ( Moderate achievement ) Level 3 : 40 - 49 % ( Adequate
achievement ) Level 2 : 30 - 39 % ( Elementary achievement ) Level 1 : 0 - 29 % ( Not achieved - Fail ) The 5 % language compensation ( edit ) Language
compensation is described by several sources : `` To the final mark is added the language compensation , which is 5 % of the mark attained by the candidate for
all non-language subjects , for candidates whose mother tongue is not English or Afrikaans . The 5 % compensates learners for the disadvantage suffered by these
candidates being instructed in a language that is not their mother tongue . ''
</item 2>

<item 3>
In Nigeria, honours degrees are classified by performance (first, upper/lower second, or third class; pass degrees are excluded). All students complete and
orally defend a substantial research project before graduation, often with a practical demonstration in science and engineering. In South Africa, an honours
degree is a postgraduate qualification in the undergraduate major, requiring at least one additional year and a research report. In the UK, degree
classifications generally reflect the final two years after specialisation. Ordinary degrees follow a separate
</item 3>

<item 4>
National Senior Certificate
To study for a bachelor 's degree at a South African university requires that the applicant has at least an NSC endorsed by Umalusi , with a pass of 30 % in the
chosen university 's language of learning and teaching , as well as a level 4 or higher in the following list of designated , 19 - credit subjects : Accounting
Agricultural Sciences Business Studies Dramatic Arts Economics Engineering Graphics and Design Geography History Consumer Studies Information Technology
Languages ( one language of learning and teaching at a higher education institution and two other recognised language subjects ) Life Sciences Mathematics
Mathematical Literacy Music Physical Sciences Religion Studies Visual Arts See also ( edit ) High school # South Africa Matriculation in South Africa
Independent Examinations Board References ( edit ) Jump up ^ SOUTH AFRICAN NATIONAL ASSEMBLY : QUESTION 757 , DATE OF PUBLICATION OF INTERNAL QUESTION PAPER :
11 / 03 / 2011 ( INTERNAL QUESTION PAPER : 06 / 2011 ) Jump up ^ SOUTH AFRICAN NATIONAL ASSEMBLY : WRITTEN REPLY TO QUESTION 469 , DATE OF PUBLICATION IN
INTERNAL QUESTION PAPER : 26 - 03 - 2007 ( INTERNAL QUESTION PAPER NO.
</item 4>

<item 5>
National Senior Certificate
National Senior certificate - wikipedia National Senior certificate Jump to : navigation , search This article needs additional citations for verification .
Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( April 2010 ) ( Learn how and
when to remove this template message ) The National Senior Certificate or NSC is a high school diploma and is the main school - leaving certificate in South
Africa . This certificate is commonly known as the matriculation ( matric ) certificate , as grade 12 is the matriculation grade . The NSC , previously known as
the Further Education and Training Certificate or FETC , replaced the Senior Certificate with effect from 2008 and was phased in starting with grade 10 in 2006
. Pupils study at least seven subjects , including two compulsory official South African languages , either Mathematics or Mathematical Literacy , Life
Orientation and three elective subjects . Subjects are all taken on the same level - there is no higher or standard grade as in the past . There are three pass
levels , each with different pass requirements.
</item 5>

<item 6>
National Senior Certificate
There are three pass levels , each with different pass requirements. First is a pass with Higher certificate , one must obtain 40 % in home language , 40 % in
two other subjects and must obtain 30 % in three other subjects . A learner who passed matric with higher certificate level , can not enroll for a University
Degree nor a Diploma at an institute of higher learning . The mean mark in any subject is usually about 55 . Only a small proportion of candidates score an ' A
' in any subject ( from as little as 2 % to a maximum of about 10 % in subjects taken by highly select groups . ) A further 8 -- 15 % are likely to gain a ' B '
and about 20 -- 25 % achieve a ' C ' grade . The National Senior Certificate is a group certificate and records an aggregate mark . The Department of Basic
Education has responsibility for general educational policy to be implemented by nine provincial education departments and private providers such as the
Independent Examinations Board ( IEB ) . There are nine provincial examination boards and three independent boards , of which the IEB is the biggest . The IEB
operates on a national level catering primarily for independent schools .
</item 6>

<item 7>
National Senior Certificate
The IEB operates on a national level catering primarily for independent schools . Contents ( hide ) 1 Subject requirements 1.1 Group A : Fundamentals (
Compulsory ) 1.2 Group B : Electives 2 Life Orientation 3 Assessment 4 Level system ( 1 to 7 ) 5 The 5 % language compensation 6 University entrance 7 See also
8 References 9 External links Subject requirements. ( edit ) Learners study at least 7 subjects - 4 compulsory and at least 3 electives . All subjects are
written on one grade only and are no longer written on Higher or Standard Grade . Not all schools offer the full range of Elective subjects listed here . Each
school may offer subjects specific to its academic orientation . For example , Agriculture Schools offer the agriculture - orientated subjects whereas technical
Schools offer the practical and mechanical - orientated subjects.
</item 7>

<item 8>
National Senior Certificate
: 10 - 2007 ) Jump up ^ Politicsweb , 3 January 2011 , `` Umalusi explains matric mark adjustments '' , Dr Sizwe Mabizela , 03 January 2011 Jump up ^
http://nbt.ac.za/ About NBT Retrieved 21 March 2011 Jump up ^ http://wced.pgwc.gov.za/circulars/circulars08/e33_08.html External links ( edit ) Department of
Education official site IEB official site Retrieved from `` https://en.wikipedia.org/w/index.php?title=National_Senior_Certificate&oldid=837110357 '' Categories
: Education in South Africa Secondary school qualifications Hidden categories : Articles needing additional references from April 2010 All articles needing
additional references Talk Contents About Wikipedia Add links This page was last edited on 18 April 2018 , at 19 : 39 . About Wikipedia
</item 8>

<item 9>
The bar examination has three parts: criminal law and procedure/enforcement; civil law, procedure and business law; and constitutional, administrative, labor,
social-security and EU law. Passing can qualify candidates for legal and judicial roles. In Ireland, King’s Inns gives students in its one-year Barrister-at-Law
course 14 exams over ten weeks (March–June), covering legal knowledge and practical skills; those below 50% may repeat in August–September. Iran has separate
Bar Association and
</item 9>

<item 10>
Bar examination
This exam is composed of three parts : Criminal Law , Criminal Procedural Law and Law of Criminal Enforcement Civil Law , Civil Procedural Law and Business Law
Constitutional Law , Administrative Law , Labor Law , Social Security Law and Law of the European Union . After passing these exams the candidate can practice
law as an attorney - at - law / barrister or as a secretary / judge at the court or as a prosecutor at the public prosecutor 's office or in - house legal
counsel or may operate individually at any field of law . Ireland ( edit ) The bar exams in Ireland are the preserve of the Honorable Society of King 's Inns ,
which runs a series of fourteen exams over ten weeks , from March to June each year , for those enrolled as students in its one - year Barrister - at - Law
degree course . These exams cover such skills as advocacy , research and opinion writing , consulting with clients , negotiation , drafting of legal documents
and knowledge of civil and criminal procedure . For those who fail to meet the requisite 50 % pass mark , repeats are held in the following August and September
.
</item 10>

<item 11>
National Senior Certificate
For example a learner who obtains a mark of zero ( 0 ) out of 300 will obtain 5 % of zero ( which is zero ) for language compensation ; a learner who obtains 10
out of 300 will receive 5 % of 10 , which is 0 , 5 marks , for language compensation ; a learner who obtains 100 out of 300 marks will obtain an additional 5
marks for language compensation . '' This kind of compensation has some impact on pass rates , but does provide significant impact at the upper end of the scale
, affecting those applying for admission to university . For example , a qualifying learner obtaining 95 % would receive 95 x 1.05 = 99.75 % ( which rounds to
100 % ) . A learner obtaining 40 % would receive 40 x 1.05 = 42.0 % . University entrance ( edit ) In addition to minimum grades required in each subject ,
universities either set their own entrance tests and / or use the National Benchmark Tests ( NBT ) .
</item 11>

<item 12>
Bachelor's degree
Honours degrees in Nigeria are differentiated only on the basis of performance . Honours degrees include the first - class degree , second - class degrees (
upper and lower ) and the third - class degree , but not the pass . All university students must do an independent research project which applies the knowledge
obtained during the previous years of study . The project work must be submitted in the semester before graduation and usually takes a significant number of
points . Further course work is not precluded during the project work , but the courses are fewer and are at an advanced level . Project work is orally defended
before the faculty and before peers . In the sciences and engineering a demonstration of the project is usually required . The exceptions are theoretical work ,
for which a media project is required . South Africa ( edit ) In South Africa , an honours degree is an additional postgraduate qualification in the same area
as the undergraduate major , and requires at least one further year of study as well as a research report .
</item 12>

<item 13>
Bachelor's degree
, M.Sc. and Ph. D . ) , but other classes may be required for an additional postgraduate diploma before such eligibility . Furthermore , all graduating students
are obliged to do the National Youth Service Corps ( NYSC ) requirement , which usually takes one year , after which they are eligible to pursue higher degrees
. The NYSC is a paramilitary service that involves students ' being posted to different parts of the country to serve in various capacities . Principal
objectives of the NYSC are to forge national cohesion , encourage students to apply their obtained knowledge to solving problems of rural Nigeria , and others .
The NYSC was established by law after the Nigerian Civil War . Polytechnical schools ( polytechnics ) in Nigeria are not considered universities . They are
mandated to educate technicians of high calibre ; they offer the OND ( ordinary national diploma ) and the HND ( higher national diploma ) . The polytechnics
focus very strongly on practical technical training . The B.Sc. and HND are compared in engineering circles but there are significant differences in training
philosophies . Honours degrees in Nigeria are differentiated only on the basis of performance .
</item 13>

<item 14>
Nigerian bachelor’s programs have a maximum duration twice the standard length; students exceeding it are usually asked to leave. Degrees include B.Sc.,
B.Tech., six-year B.Arch., and specialized programs. Engineering degrees generally require SIWES, and final-year students complete a thesis/project alongside
coursework. Honours classifications are first, upper/lower second, and third; pass degrees have no honours. First- and second-class graduates can proceed
directly to postgraduate study, while others may
</item 14>

<item 15>
National Senior Certificate
Citizenship and Responsibility , this section teaches learners about their rights and their duties as citizens . Assessment ( edit ) There are three types of
subjects : General Subjects An end - of - year examination : 75 % of the total mark Portfolio ( Continuous Assessment ) : 25 % of the total mark Practical
Subjects An end - of - year examination : 50 % of the total mark Portfolio ( Continuous Assessment ) : 25 % of the total mark Practical component : 25 % of the
total mark Language Subjects An end - of - year examination : 50 % of the total mark Portfolio ( Continuous Assessment ) : 25 % of the total mark Oral
Examination : 25 % of the total mark Continuous Assessment ( CASS ) includes all the tests , examinations , tasks , activities , orals and projects done
throughout the year . Matric results are usually out of 400 marks .
</item 15>

<item 16>
Bachelor's degree
In cases of poor performance , the time limit is double the standard amount of time . For example , one may not study for more than 10 years for a five - year
course . Students are normally asked to leave if they must take longer . Nigerian universities offer B.Sc. , B. Tech. ( usually from Universities of Technology
) , B. Arch . ( six years ) , and other specialized undergraduate degrees , such as B. Eng . Science undergraduate degrees may require six months or a semester
dedicated to SIWES ( Students Industrial Work Experience Scheme ) but it is usually mandatory for all engineering degrees . A semester for project work / thesis
is required , not excluding course work , during the bachelor thesis in the final year . The classifications of degrees : first - class , second - class ( upper
and lower ) , third - class ( with honours ; i.e. , B.Sc . ( Hons ) ) and a pass ( no honours ) . First - and second - class graduates are immediately eligible
for advanced postgraduate degrees ( i.e. , M.Sc. and Ph. D . )
</item 16>

<item 17>
Bar examination
To be called to the Singaporean Bar , all law graduates must complete the following : Sit for , and pass the Singapore Bar Examinations ( Part B) . Completed a
six - month training contract known as the Practice Training Contract with a local law firm , or practice . Subject to an order from Court , legal trainees who
have completed at least three months of their Practice Training Contract , as well as sat for and passed the Singapore Bar Examinations ( Part B ) , are able to
seek partial admission to the Bar . By applying to the Court to be part - called , candidates are granted the right to appear before the Court in specific
circumstances . In addition , all law graduates of non-Singaporean university must complete the following additional requirements : Sit for , and pass the
Singapore Bar Examinations ( Part A ) . The five subjects which are offered in this exam are , Administrative and Constitutional Law , Company Law , Criminal
Law , Evidence , and Land Law . All foreign university graduates are required to pass this exam to prove competence in Singaporean law . Part A of the Bar
Examinations are administered by SILE as well .
</item 17>

<item 18>
National Senior Certificate
( Written reply to parliamentary question in 2011 ) `` The compensation applies to learners whose first language is neither English nor Afrikaans and who offer
an African language as their first language . They receive an additional 5 % on their non-language subjects . The measure was first introduced in 1999 by the
South African Certification Council . '' ( Written reply to parliamentary question in 2007 , ) Dr Sizwe Mabizela , Chairperson of Council , Umalusi has provided
further explanation : `` This is the most misunderstood concept in this country . In terms of the policy on language compensation , learners who offer an
African language as Home Language and do not offer Afrikaans or English as Home language qualify for a 5 % language compensation on the mark they have obtained
in a non-language subject .
</item 18>

<item 19>
South Africa’s National Senior Certificate (NSC), commonly called matric, is the main high-school leaving qualification. It replaced the Further Education and
Training Certificate from 2008. Learners take at least seven subjects: four compulsory (two official languages, Mathematics or Mathematical Literacy, and Life
Orientation) plus at least three electives. Assessment combines exams with continuous assessment, and practical or language subjects include additional
components. Results use seven achievement levels, from 0–29% (fail) to
</item 19>

<item 20>
National Senior Certificate
V Group a : fundamentals ( compulsory ) ( edit ) Learners must study 4 compulsory subjects , Two official languages of South Africa must be studied : Afrikaans
English Ndebele Northern Sotho Sesotho Siswati Tsonga Tswana Venda Xhosa Zulu Mathematics or Mathematical Literacy Life Orientation Group B : electives ( edit )
At least 3 subjects from the following : Accounting Agricultural Management Practices Agricultural Sciences Agricultural Technology Business Studies Civil
Technology Computer Applications Technology ( previously Computer Studies Standard Grade - Literacy ) Consumer Studies Dance Studies Design Dramatic Arts
Economics Electrical Technology Engineering Graphics & Design Geography History Hospitality Studies ( previously Home Economics ) Information Technology (
previously Computer Studies Higher Grade - Programming ) Life Sciences ( previously Biology ) Mechanical Technology Music Physical Science Religion Studies
Second Additional Language Third Additional Language Tourism Visual Arts Life Orientation ( edit ) Life Orientation ( colloquially abbreviated as `` LO '' ) has
been introduced into the senior high school phase as an examination subject . Life Orientation is a broad - learning subject that covers non-academic skills
needed in everyday life .
</item 20>
=== END ITEM id=1773499a94bb6f63 ===

=== ITEM id=0983d392444f9338 ===
Gold sentences and facts:
Sentence 0: Gina Tognoni / toʊnˈjoʊni / ( born November 28 , 1973 ) is an American actress , best known for her work with American daytime soap operas . Her most notable performances include Kelly Cramer on One Life to Live and Dinah Marler on Guiding Light . She is currently starring as Phyllis Summers on The Young and the Restless .
  Fact 0.0: Gina Tognoni was born on November 28, 1973.
  Fact 0.1: Gina Tognoni is an American actress.
  Fact 0.2: Gina Tognoni is best known for her work with American daytime soap operas.
  Fact 0.3: Gina Tognoni's most notable performances include Kelly Cramer on One Life to Live.
  Fact 0.4: Gina Tognoni's most notable performances include Dinah Marler on Guiding Light.
  Fact 0.5: Gina Tognoni is currently starring as Phyllis Summers on The Young and the Restless.
Sentence 1: Gina Tognoni ( 1973 - 11 - 28 ) November 28 , 1973 ( age 44 ) St. Louis , Missouri , U.S. Occupation Actress businesswoman Years active 1995 -- present Television Guiding Light ( 2004 -- 2009 ) One Life to Live ( 1995 -- 2001 , 2002 , 2010 -- 2011 ) The Young and the Restless ( 2014 -- present ) Spouse ( s ) Joseph Chiarello ( m . 2009 )
  Fact 1.0: Gina Tognoni was born on November 28, 1973.
  Fact 1.1: Gina Tognoni is age 44.
  Fact 1.2: Gina Tognoni was born in St. Louis, Missouri, U.S.
  Fact 1.3: Gina Tognoni's occupations are actress and businesswoman.
  Fact 1.4: Gina Tognoni's years active are 1995 to present.
  Fact 1.5: Gina Tognoni was on Guiding Light from 2004 to 2009.
  Fact 1.6: Gina Tognoni was on One Life to Live from 1995 to 2001, in 2002, and from 2010 to 2011.
  Fact 1.7: Gina Tognoni was on The Young and the Restless from 2014 to present.
  Fact 1.8: Gina Tognoni's spouse is Joseph Chiarello.
  Fact 1.9: Gina Tognoni married Joseph Chiarello in 2009.

Retrieved items:
<item 1>
Gina Tognoni
1986 ) Kathleen Noone ( 1987 ) Ellen Wheeler ( 1988 ) Nancy Lee Grahn / Debbi Morgan ( 1989 ) Julia Barr ( 1990 ) Jess Walton ( 1991 ) Maeve Kinkead ( 1992 )
Ellen Parker ( 1993 ) Susan Haskell ( 1994 ) Rena Sofer ( 1995 ) Anna Holbrook ( 1996 ) Michelle Stafford ( 1997 ) Julia Barr ( 1998 ) Sharon Case ( 1999 )
Sarah Joy Brown ( 2000 ) Lesli Kay ( 2001 ) Crystal Chappell ( 2002 ) Vanessa Marcil ( 2003 ) Cady McClain ( 2004 ) Natalia Livingston ( 2005 ) Gina Tognoni (
2006 ) Genie Francis ( 2007 ) Gina Tognoni ( 2008 ) Tamara Braun ( 2009 ) Julie Pinson ( 2010 ) Heather Tom ( 2011 ) Nancy Lee Grahn ( 2012 ) Julie Berman (
2013 ) Amelia Heinle ( 2014 ) Amelia Heinle ( 2015 ) Jessica Collins ( 2016 ) Kate Mansi
</item 1>

<item 2>
Sheila Carter
Despite being a regular cast member on The Bold and the Beautiful , Brown returned to The Young and the Restless for several guest appearances beginning on
October 27 , 1992 . Brown departed on November 5 , 1992 , and reappeared for one episode on December 23 , 1992 . She continued making appearance from January 7
to 14 , 1993 , February 19 , 1993 , to March 2 , 1993 , October 11 , 1993 , October 19 to 27 , 1993 , January 12 , 1994 , and February 28 , 1995 , until March 2
, 1995 . In July 2005 , after a 10 - year absence from The Young and the Restless , it was announced that Brown was to reprise the role . At the time , Brown
had been appearing on ABC 's One Life to Live as Paige Miller , and Brown reportedly opted to leave the role when ABC was unable to match the financial terms of
a contract offered to her by CBS . She returned on August 5 , 2005 , and her run ended on January 11 , 2006 .
</item 2>

<item 3>
Sheila Carter
When Massimo tries ( unsuccessfully ) to trick Sheila into handing over the infant , she and Sugar run away . Brooke and Nick are soon rescued ; however , it is
believed that Ridge had been burned to death in the foundry Sheila stashed him in . Soon after , it is revealed that Ridge had survived , and he reunites with
Brooke on the island . 2005 -- 07 ( edit ) Sheila returns to Genoa City ( on The Young and the Restless ) after being unseen for ten years , and begins
terrorizing Lauren once again , by indirectly turning her now - adult son Scott ( Blair Redford ) against her , under the alias Brenda Harris . It is soon
revealed that the woman in the psychiatric hospital who was believed to be Sheila is actually Sugar -- Sheila had tricked her into having plastic surgery in
order to look just like Sheila , and then turned Sugar in to the police . Meanwhile , the real Sheila develops another persona , Jennifer Mitchell , by wearing
a fake nose , wig , and speaking in a British accent . She allies with Tom Fisher ( Roscoe Born ) , who helps her in her scheme to poison Lauren with a necklace
that Scott offers to his mother as a gift .
</item 3>

<item 4>
Gina Tognoni
She is currently starring as Phyllis Summers on The Young and the Restless . Contents ( hide ) 1 Career 2 Personal life 3 Filmography 4 Awards and nominations 5
References 6 External links Career ( edit ) Tognoni is known for her roles on daytime television soap operas . In 1995 , she made her soap debut as Kelly Cramer
in ABC 's One Life to Live . She appeared on the show until 2001 . In April 2001 , it was announced that Tognoni , after six years with the show , had decided
not to renew her contract with the series . Tognoni returned to daytime television as Dinah Marler on CBS 's Guiding Light in July 2004 , and won her first
Daytime Emmy Award for Outstanding Supporting Actress in a Drama Series in 2006 for her work on the show . In 2007 , she was nominated again in the same
category but lost to Genie Francis . She won her second Emmy in 2008 , becoming only the second actress to be a repeat winner in the Supporting Actress category
.
</item 4>

<item 5>
Sheila Carter
Sheila continues to insinuate herself into Eric 's life , faking a concussion after a catfight with Quinn to manipulate Eric into letting her stay in the
Forrester mansion . Sheila blackmails her ex-husband , James Warwick , into lying about the severity of her condition . Critical reception ( edit ) Sheila is
often considered to be one of the most popular villains in daytime . Kimberlin Brown was nominated for a Daytime Emmy in the role as Outstanding Supporting
Actress in 1993 . With the global success of The Bold and the Beautiful , Sheila is arguably the most recognisable soap opera villain in the world . References
( edit ) ^ Jump up to : `` About Y&R : Who 's Who in Los Angeles - Sheila Carter '' . SoapCental . Retrieved 16 September 2012 . ^ Jump up to : Kroll , Dan J. (
9 July 2005 ) . `` Y&R confirms the return of Kimberlin Brown '' . SoapCentral . Retrieved 16 September 2012 . Jump up ^ `` The Young and the Restless : Friday
, 5th August 2005 '' . CBS.com .
</item 5>

<item 6>
Sheila Carter
Sheila Carter - Wikipedia Sheila Carter Jump to : navigation , search Sheila Carter Kimberlin Brown as Sheila Carter The Young and the Restless character
Portrayed by Kimberlin Brown ( 1990 -- ) Michelle Stafford ( 2006 -- 07 ) Duration 1990 -- 98 2002 -- 03 2005 -- 07 2017 -- First appearance May 1990 Created by
William J. Bell Introduced by Edward J. Scott ( 1990 , 1992 -- 95 ) Lee Phillip Bell ( 1992 ) Bradley Bell ( 2002 -- 03 ) John F. Smith ( 2005 ) Lynn Marie
Latham and Josh Griffith ( 2006 ) Bradley Bell and Michael Minnis ( 2017 ) Crossover appearances The Bold and the Beautiful Classification Present ; regular
Profile Other names Sheila Grainger Sheila Forrester Sheila Warwick Sybil Weller Sheila Lovejoy Brenda Harris Jennifer Mitchell Phyllis Newman Betsy Occupation
Waitress Executive assistant Nurse Residence Los Angeles , California Michelle Stafford as Sheila Carter ( show ) Family Family Carter Mother Molly Carter
Sisters Sarah Smythe Husband Scott Grainger , Sr.
</item 6>

<item 7>
Sheila Carter
She then uses crutches to walk , has a seat and asks him for a new face . Months later : it is revealed that Sheila Carter is still alive , had plastic surgery
to look like Phyllis Summers Newman ( Michelle Stafford ) , and that Paul Williams had been hiding the fact that he had been keeping her locked in a cage she
had constructed in an abandoned warehouse . Ultimately , Sheila is determined to escape and take Phyllis 's place in order to infiltrate Michael and Lauren 's
lives . Sheila is accidentally freed from the prison she created for Lauren by Maggie Sullivan , Paul 's girlfriend . After acting as a kidnap victim and
pleading for Maggie 's help , Maggie sets her free but Sheila chokes her unconscious , steals her gun , and then shoots her , but Maggie survives . Subsequently
, Paul returns to the warehouse only to be ambushed by Sheila who imprisons both Paul and Maggie in that cage . Sheila then went to Phyllis ' , tied her up and
waited for Lauren and baby Fen to arrive while taunting Phyllis about how great it would be to take over her life with her husband Nicholas Newman ( Joshua
Morrow ) and her baby Summer .
</item 7>

<item 8>
Sheila Carter
. Daytime Confidential . Retrieved 16 September 2012 . ^ Jump up to : Kroll , Dan J. ( 30 November 2009 ) . `` Is Kimberlin Brown returning to The Young and the
Restless ? '' . SoapCentral . Retrieved 16 September 2012 . Jump up ^ Logan , Michael ( June 9 , 2017 ) . `` Kimberlin Brown Returns to The Bold and the
Beautiful as Supervillain Sheila Carter '' . TV Insider . United States : CBS Interactive . Retrieved June 10 , 2017 . Jump up ^ Logan , Michael ( June 19 ,
2017 ) . `` The Bold and the Beautiful : EP Bradley Bell Answers Our Burning Sheila Carter Questions '' . TV Insider . United States : TVGM Holdings LLC .
Retrieved June 19 , 2017 . Jump up ^ Kimberlin Brown ( 1992 ) . The Bold and the Beautiful May 1992 Promo Sheila . CBS Daytime . Retrieved 7 November 2012 .
Jump up ^ Kimberlin Brown ( 2008 ) .
</item 8>

<item 9>
Gina Tognoni
The two were married May 16 , 2009 . Filmography ( edit ) List of acting performances in film and television Year Title Role Notes 1995 -- 2001 , 2002 , 2010 --
2011 One Life to Live Kelly Cramer Series regular 2002 Pride & Loyalty Stephanie 2003 Fastlane Gabriella Episode : `` Iced '' 2003 This Time Around Cara Cabot
Television film 2003 Phenomenon II Officer Claire Television film 2004 -- 2009 Guiding Light Dinah Marler Series regular 2005 Law & Order : Special Victims Unit
Officer Kristen Vaill Episode : `` Goliath '' 2005 Art Barbara Short film 2006 The Sopranos Catherine Lipman Episode : `` The Fleshy Part of the Thigh '' 2009
Venice : The Series Sami Nelson Web series 2011 In the Family Nurse Jackson 2014 -- present The Young and the Restless Phyllis Summers Series regular Awards and
nominations ( edit ) List of acting awards and nominations Year Award Title Result Ref .
</item 9>

<item 10>
Gina Tognoni
Gina Tognoni - wikipedia Gina Tognoni Jump to : navigation , search Gina Tognoni ( 1973 - 11 - 28 ) November 28 , 1973 ( age 44 ) St. Louis , Missouri , U.S.
Occupation Actress businesswoman Years active 1995 -- present Television Guiding Light ( 2004 -- 2009 ) One Life to Live ( 1995 -- 2001 , 2002 , 2010 -- 2011 )
The Young and the Restless ( 2014 -- present ) Spouse ( s ) Joseph Chiarello ( m . 2009 ) Gina Tognoni / toʊnˈjoʊni / ( born November 28 , 1973 ) is an American
actress , best known for her work with American daytime soap operas . Her most notable performances include Kelly Cramer on One Life to Live and Dinah Marler on
Guiding Light . She is currently starring as Phyllis Summers on The Young and the Restless .
</item 10>

<item 11>
Sheila Carter
Forrester Steffy Forrester Thomas Forrester Quinn Fuller Brooke Logan Hope Logan Katie Logan Coco Spectra Sally Spectra Shirley Spectra Bill Spencer Caroline
Spencer Liam Spencer Wyatt Spencer Recurring characters Alison Montgomery Justin Barber Bradley Baker Julius Avant Vivienne Avant Saul Feinberg Antonio
Dominguez Thorne Forrester Felicia Forrester Kristen Forrester Bridget Forrester C.J. Garrison Deacon Sharpe Taylor Hayes Donna Logan Sasha Thompson Carter
Walton James Warwick Charlie Webber John Forrester Jarrett Maxwell Mateo Darlita Notable previous characters Ashley Abbott Adam Alexander Macy Alexander Morgan
DeWitt Deveney Dixon Dante Damiano Kimberly Fairchild Lauren Fenmore Aly Forrester Caroline Spencer Darla Einstein Margo Lynley Dayzee Leigh Marcus Forrester
Maggie Forrester Jessica Forrester Phoebe Forrester Stephanie Forrester Clarke Garrison Agnes Jones Whipple Jones Oliver Jones Owen Knight Beth Logan Stephen
Logan Storm Logan Erica Lovejoy Jake Maclaine Mark Maclaine Massimo Marone Jackie Marone Nick Marone Oscar Marone Amber Moore Sally Spectra Bill Spencer Karen
Spencer Danielle Spencer Production crew Executive Producer Bradley Bell Head Writers Bradley Bell Michael Minnis Creators William J.
</item 11>

<item 12>
Sheila Carter
and Colleen Daniel and Lily Devon and Hilary `` Nadia 's Theme '' ( hide ) The Young and the Restless characters Present and future characters Ashley Abbott
Billy Abbott Jack Abbott Jill Abbott John Abbott Johnny Abbott Traci Abbott Cane Ashby Charlie Ashby Mattie Ashby Sam Ashby Lily Winters Colin Atkinson Fenmore
Baldwin Michael Baldwin Gloria Abbott Bardwell Jeffrey Bardwell Christine Blair Mariah Copeland Hilary Curtis Lauren Fenmore Kevin Fisher Scotty Grainger Devon
Hamilton Reed Hellstrom Anita Lawson Dina Mergeron Chloe Mitchell Leslie Michaelson Abby Newman Chelsea Lawson Christian Newman Connor Newman Faith Newman Katie
Newman Nicholas Newman Nikki Newman Noah Newman Sharon Newman Summer Newman Victor Newman Victoria Newman Stitch Rayburn Barton Shelby Phyllis Summers Esther
Valentine Paul Williams Neil Winters ( hide ) Past characters Kyle Abbott Kelly Andrews Genevieve Atkinson Avery Bailey Clark Eden Baldwin Isabella Braña
Mackenzie Browning Brad Carlton Colleen Carlton Daisy Carter Sheila Carter Chance Chancellor Katherine Chancellor Joe Clark Matt Clark Greg Foster Dr. Snapper
Foster Sam Gibson Diego Guittierez Nathan Hastings Jana Hawkes J.T.
</item 12>

<item 13>
Gina Tognoni
In 2009 , after CBS canceled Guiding Light , Tognoni returned to her role as Kelly Cramer on One Life to Live . Also it was reported that Tognoni was in talks
with several soaps for her post-Guiding Light gig . Following the April 2011 cancelation of One Life to Live and All My Children , it was announced that Tognoni
and co-star Tom Degnan , who was portraying Joey Buchanan at the time , would exit the series before its January 2012 finale . In addition to her career on
soaps , Tognoni had guest - starring roles in Law & Order : Special Victims Unit and The Sopranos , and co-starred in a number of television shows and
independent films . On May 22 , 2014 , it was announced that Tognoni was cast as Phyllis Summers in CBS 's The Young and the Restless , replacing Michelle
Stafford . Tognoni made her debut on August 11 , 2014 . Personal Life ( edit ) Tognoni was born in St. Louis , Missouri .
</item 13>

<item 14>
Sheila Carter
She has also had conflicts with Stephanie Forrester , Maggie Forrester , Amber Moore , Taylor Hayes , Brooke Logan , Phyllis Summers and Quinn Fuller . Contents
( hide ) 1 Casting and creation 2 Development 3 Storylines 3.1 1990 -- 92 3.2 1992 -- 98 3.3 2002 -- 03 3.4 2005 -- 07 3.5 2010 , 2012 3.6 2017 -- 4 Critical
reception 5 References 6 External links Casting and creation ( edit ) The role was portrayed by Kimberlin Brown for a total of 16 years . Her first run was on
The Young and the Restless from May 1990 to May 20 , 1992 , when the character crossed over to The Bold and the Beautiful from May 21 , 1992 , to October 2 ,
1998 , again from May 24 to November 5 , 2002 , and again finally from September 26 to October 10 , 2003 .
</item 14>

<item 15>
Gina Tognoni
( 2009 - 06 - 08 ) . `` Gina Tognoni close to deciding on her post-GL career '' . SoapCentral . Retrieved June 28 , 2012 . Jump up ^ `` AMC and OLTL Canceled ''
. Soap Opera Digest . Soapoperadigest.com. 2011 - 04 - 14 . Retrieved June 28 , 2012 . Jump up ^ Kroll , Dan J. ( 2011 - 06 - 07 ) . `` Gina Tognoni , Tom
Degnan exiting OLTL this summer '' . SoapCentral . Retrieved June 28 , 2012 . Jump up ^ Fairman , Michael ( 2011 - 05 - 31 ) . `` Is Gina Tognoni headed out of
One Life to Live early ? '' . Michael Fairman On - Air On - Soaps . Retrieved June 28 , 2012 . Jump up ^ SOD ( May 22 , 2014 ) . `` GINA TOGNONI IS Y&R 'S NEW
PHYLLIS ! '' . Soap Opera Digest .
</item 15>

<item 16>
Sheila Carter
Having herself had plastic surgery to resemble Lauren , Sarah holds both Phyllis and Lauren responsible for her sister 's death . Sarah devises a plan with
Daisy Carter and Ryder Callahan , Sheila 's twins with Tom Fisher , to take over Lauren 's life and riches . The plan fails , with Lauren shooting and killing
Sarah in self - defense to Sarah 's attempt to fire her gun at Phyllis . In 2012 , a woman claiming to be Daisy 's mother checks her out of a mental institution
, signing the name `` Sheila Carter '' on the release form . Michael has said signature analyzed to see if it fits Sheila 's handwriting , and results turn out
to be inconclusive . 2017 -- ( edit ) Sheila ( Brown ) returns to Los Angeles in June 2017 . When she attempts to leave Katie Logan ( Heather Tom ) 's home
without being noticed , Quinn Forrester ( Rena Sofer ) hears her leaving , immediately asking who she is . Introducing herself as a friend of the Logan family ,
Sheila reveals herself to Katie , making for her assistance in making amends with those she had wronged in Los Angeles .
</item 16>

<item 17>
Sheila Carter
CBS.com . Retrieved 16 September 2012 . Jump up ^ `` The Young and the Restless : Wednesday , 11th January 2006 '' . CBS.com . Retrieved 16 September 2012 .
Jump up ^ `` The Young and the Restless : Thursday , 28th December 2006 '' . CBS.com . Retrieved 16 September 2012 . Jump up ^ `` Michelle Stafford Playing
Sheila Carter on The Young and the Restless '' . She Knows Soaps . Retrieved 16 September 2012 . Jump up ^ Kimberlin Brown ( 2007 ) . KB Interview Nov 2007 .
KOUS News . Retrieved 16 September 2012 . Jump up ^ `` The Young and the Restless : Friday , 9th February 2007 '' . CBS.com . Retrieved 16 September 2012 . Jump
up ^ Kerr , Luke ( 28 August 2009 ) . `` Could Kimberlin Brown Return to B&B ? '' . Daytime Confidential . Retrieved 16 September 2012 .
</item 17>

<item 18>
Sheila Carter
After Lauren arrived she was tied up , and Sheila flees with Phyllis and babies Fen and Summer as hostages . By this time , Michael arrives at the warehouse and
frees Paul and Maggie , the latter being taken to the hospital . Posing as an elderly woman named Betsy , Sheila takes Phyllis , Summer , and Fen to a nearby
retirement home to hide out . After learning of their location , Lauren goes to that home carrying a gun in her purse . Following a tip from a neighbor , Lauren
finds Sheila 's apartment and forces her way inside . Sheila and Phyllis then argue over who is who , and Lauren screams at them to stop . Sheila then runs to
grab baby Summer in order to use her as a shield against Lauren ; Phyllis tells Lauren to point the gun at her to protect her daughter , and a frightened Lauren
, realizing the real Phyllis would never put her daughter in the line of fire , turns to Sheila and shoots her . Sheila is then declared dead at the scene .
2010 , 2012 ( edit ) In 2010 , Sarah Smythe , Sheila Carter 's sister , arrives in town .
</item 18>

<item 19>
Sheila Carter
( 1991 -- 92 ) Eric Forrester ( 1993 -- 95 ) James Warwick ( 1997 -- 98 ) Sons Ryder Callahan Daughters Mary Carter Warwick Diana Carter Daisy Carter
Granddaughters Lucy Romalotti Sheila Carter is a fictional character from The Young and the Restless and The Bold and the Beautiful , American soap operas on
the CBS network . Created by William J. Bell , the role was introduced in 1990 -- by Edward J. Scott -- under the portrayal of Kimberlin Brown , who portrayed
the role for many intervals on both soaps until 2006 . That same year , Michelle Stafford took over the role , after Sheila had plastic surgery to look like
Phyllis Summers . Brown returned to the role of Sheila on The Bold and the Beautiful , beginning on June 9 , 2017 . Sheila is known as a villain . A significant
portion of Sheila 's history on both soaps revolves around her long - running conflict with Lauren Fenmore , whom she has attempted to kill on multiple
occasions .
</item 19>

<item 20>
Sheila Carter
However , that December , the character returned , though not portrayed by Brown , but by Michelle Stafford , who in addition portrayed Phyllis Summers . For
the reason of Brown not returning to the role , the actress said : `` I had a bad accident last year , and when they wanted me back in November , I really could
n't go at that time , and that 's why I came back looking like somebody else . '' Stafford only portrayed the role for two months until February 9 , 2007 , when
Sheila was shot by her longtime enemy Lauren Fenmore and presumed dead . In 2009 , reports speculated that Brown would reprise the role again on The Bold and
the Beautiful , which was followed by more rumors speculating a return to The Young and the Restless . `` I actually got a call from ( B&B head writer and
executive producer ) Brad Bell a while back asking if I 'd be interested in coming back , and I said , ' Sure ! ' The thing with daytime is that the storylines
are ( written ) so far in advance , you just never know when ( you might be needed ) , '' Brown said at the time .
</item 20>
=== END ITEM id=0983d392444f9338 ===

=== ITEM id=5a550affcf5fc5ae ===
Gold sentences and facts:
Sentence 0: No . Name Field Affiliation Date of Appointment Date of Retirement Roopa Ganguly Art Bharatiya Janata Party 04 - Oct - 2016 03 - Oct - 2022 Sambhaji Raje Social work Bharatiya Janata Party 07 - Jun - 2016 03 - May - 2022 Suresh Gopi Art Bharatiya Janata Party 25 - Apr - 2016 24 - Apr - 2022 Subramanian Swamy Economics Bharatiya Janata Party 25 - Apr - 2016 24 - Apr - 2022 5 Narendra Jadhav Economics Nominated 25 - Apr - 2016 24 - Apr - 2022 6 Mary Kom Sport Nominated 25 - Apr - 2016 24 - Apr - 2022 7 Swapan Dasgupta Journalism Nominated 25 - Apr - 2016 24 - Apr - 2022 8 K.T.S. Tulsi Law Nominated 25 - Feb - 2014 24 - Feb - 2020 9 K. Parasaran Law Nominated 09 - Jun - 2012 28 - Jun - 2018 10 Rekha Art Nominated 27 - Apr - 2012 26 - Apr - 2018 11 Sachin Tendulkar Social service Nominated 27 - Apr - 2012 26 - Apr - 2018 12 Anu Aga Business Nominated 27 - Apr - 2012 26 - Apr - 2018
  Fact 0.0: Roopa Ganguly's field is Art and affiliation is Bharatiya Janata Party, with appointment on 04-Oct-2016 and retirement on 03-Oct-2022.
  Fact 0.1: Sambhaji Raje's field is Social work and affiliation is Bharatiya Janata Party, with appointment on 07-Jun-2016 and retirement on 03-May-2022.
  Fact 0.2: Suresh Gopi's field is Art and affiliation is Bharatiya Janata Party, with appointment on 25-Apr-2016 and retirement on 24-Apr-2022.
  Fact 0.3: Subramanian Swamy's field is Economics and affiliation is Bharatiya Janata Party, with appointment on 25-Apr-2016 and retirement on 24-Apr-2022.
  Fact 0.4: Narendra Jadhav (No. 5) has field Economics and affiliation Nominated, with appointment on 25-Apr-2016 and retirement on 24-Apr-2022.
  Fact 0.5: Mary Kom (No. 6) has field Sport and affiliation Nominated, with appointment on 25-Apr-2016 and retirement on 24-Apr-2022.
  Fact 0.6: Swapan Dasgupta (No. 7) has field Journalism and affiliation Nominated, with appointment on 25-Apr-2016 and retirement on 24-Apr-2022.
  Fact 0.7: K.T.S. Tulsi (No. 8) has field Law and affiliation Nominated, with appointment on 25-Feb-2014 and retirement on 24-Feb-2020.
  Fact 0.8: K. Parasaran (No. 9) has field Law and affiliation Nominated, with appointment on 09-Jun-2012 and retirement on 28-Jun-2018.
  Fact 0.9: Rekha (No. 10) has field Art and affiliation Nominated, with appointment on 27-Apr-2012 and retirement on 26-Apr-2018.
  Fact 0.10: Sachin Tendulkar (No. 11) has field Social service and affiliation Nominated, with appointment on 27-Apr-2012 and retirement on 26-Apr-2018.
  Fact 0.11: Anu Aga (No. 12) has field Business and affiliation Nominated, with appointment on 27-Apr-2012 and retirement on 26-Apr-2018.

Retrieved items:
<item 1>
List of nominated members of Rajya Sabha
No . Name Field Affiliation Date of Appointment Date of Retirement Roopa Ganguly Art Bharatiya Janata Party 04 - Oct - 2016 03 - Oct - 2022 Sambhaji Raje Social
work Bharatiya Janata Party 07 - Jun - 2016 03 - May - 2022 Suresh Gopi Art Bharatiya Janata Party 25 - Apr - 2016 24 - Apr - 2022 Subramanian Swamy Economics
Bharatiya Janata Party 25 - Apr - 2016 24 - Apr - 2022 5 Narendra Jadhav Economics Nominated 25 - Apr - 2016 24 - Apr - 2022 6 Mary Kom Sport Nominated 25 - Apr
- 2016 24 - Apr - 2022 7 Swapan Dasgupta Journalism Nominated 25 - Apr - 2016 24 - Apr - 2022 8 K.T.S.
</item 1>

<item 2>
List of nominated members of Rajya Sabha
Dutta 1993 -- 1999 85 -- Maulana Habibur Rahman Nomani 1993 -- 1999 86 Nirmala Deshpande 1997 -- 1999 and 2004 -- 2010 87 Shabana Azmi 1997 -- 2003 88 -- P.
Selvie Das 1997 -- 2003 89 -- Kartar Singh Duggal 1997 -- 2003 90 Kuldip Nayyar 1997 -- 2003 91 -- Raja Ramanna 1997 -- 2003 92 C.
</item 2>

<item 3>
List of nominated members of Rajya Sabha
Tulsi 2014 - 2020 125 Subramanian Swamy 2016 - 2022 126 MC Mary Kom 2016 - 2022 127 Narendra Jadhav 2016 - 2022 129 Suresh Gopi 2016 - 2022 130 -- Swapan
Dasgupta 2016 - 2022 131 -- Sambhaji Raje 2016 - 2022 132 -- Roopa Ganguly 2016 - 2022 References ( edit ) Nominated Members since 1952 Narender Kumar Current
list of Nominated Members Specific Jump up ^ `` Statewise List '' . 164.100. 47.5 . Retrieved 12 June 2016 . Jump up ^
http://164.100.47.5/Newmembers/partymemberlist.aspx ^ Jump up to : `` Statewise Retirement '' . 164.100. 47.5 . Retrieved 12 June 2016 .
</item 3>

<item 4>
List of nominated members of Rajya Sabha
Krishnamachari 1961 -- 1967 24 -- R.R. Diwakar 1962 -- 1968 25 -- Gopal Singh 1962 -- 1968 26 -- M. Ajmal Khan 1964 -- 1972 27 -- Satyavrata Siddhantalankar
1964 -- 1968 28 Shakuntala Paranjpye 1964 -- 1970 29 -- Badri Nath Prasad 1964 -- 1970 30 -- G. Ramachandran 1964 -- 1970 31 -- M.N. Kaul 1964 -- 1972 32 --
Harivanshrai Bachchan 1966 -- 1972 33 -- Dhananjay Ramchandra Gadgil 1966 -- 1972 34 -- M.C.
</item 4>

<item 5>
List of nominated members of Rajya Sabha
Tiwari 1982 -- 1984 63 -- Ghulam Rasool Kar 1984 -- 1987 64 -- Tindivanam K. Ramamurthy 1984 -- 1990 65 -- H.L. Kapur 1985 -- 1988 66 Salim Ali 1985 -- 1988 67
-- Purushottam Kakodkar 1985 -- 1991 68 Ela Bhatt 1986 -- 1988 69 -- Amrita Pritam 1986 -- 1992 70 M.F. Husain 1986 -- 1992 71 R.K.
</item 5>

<item 6>
List of nominated members of Rajya Sabha
Kasturirangan 2003 -- 2009 102 -- Narayan Singh Manaklao 2003 -- 2009 103 -- Vidya Niwas Misra 2003 -- 2009 104 -- Chandan Mitra 2003 -- 2009 105 Dara Singh
2003 -- 2009 106 Kapila Vatsyayan 2006 -- 2012 107 Ram Jethmalani 2006 -- 2009 108 -- Shobhana Bhartia 2006 -- 2012 109 Shyam Benegal 2006 -- 2012 110 M.S.
Swaminathan 2007 -- 2013 111 -- C. Rangarajan 2008 -- 2010 112 -- H.K.
</item 6>

<item 7>
List of nominated members of Rajya Sabha
Narayana Reddy 1997 -- 2003 93 Mrinal Sen 1997 -- 2003 94 -- Chaudhary Harmohan Singh Yadav 1997 -- 2003 95 -- Nanaji Deshmukh 1999 -- 2005 96 Lata Mangeshkar
1999 -- 2005 97 -- Fali Nariman 1999 -- 2005 98 -- Cho Ramaswamy 1999 -- 2005 99 Hema Malini 2003 -- 2009 100 -- Bimal Jalan 2003 -- 2009 101 K.
</item 7>

<item 8>
List of nominated members of Rajya Sabha
Daphtary 1972 -- 1978 47 -- Habib Tanvir 1972 -- 1978 48 -- Krishna Kriplani 1974 -- 1980 49 Lokesh Chandra 1974 -- 1986 50 -- Scato Swu 1974 -- 1986 51 -- B.N.
Banerjee 1976 -- 1982 52 -- Malcolm Adiseshiah 1978 -- 1984 53 -- Fathema Ismail 1978 -- 1984 54 -- Pandurang Dharmaji Jadhav 1978 -- 1984 55 -- Bhagwati Charan
Varma 1978 -- 1984 56 Nargis Dutt 1980 -- 1986 57 Khushwant Singh 1980 -- 1986 58 -- Asima Chatterjee 1982 -- 1990 59 Sivaji Ganesan 1982 -- 1986 60 --
Hayatullah Ansari 1982 -- 1988 61 -- Madan Bhatia 1982 -- 1994 62 -- V.N.
</item 8>

<item 9>
List of nominated members of Rajya Sabha
Husain 1986 -- 1992 71 R.K. Narayan 1986 -- 1992 72 Ravi Shankar 1986 -- 1992 73 -- Syeda Anwara Taimur 1988 -- 1990 74 -- Sat Paul Mittal 1988 -- 1994 75 --
Bishambhar Nath Pande 1988 -- 1994 76 -- Mohammad Yunus 1989 -- 1995 77 Prakash Ambedkar 1990 -- 1996 78 Jagmohan 1990 -- 1996 79 -- Bhupinder Singh Mann 1990
-- 1996 80 -- Russi Karanjia 1991 -- 1997 81 -- Mahendra Prasad 1993 -- 1994 82 -- M. Aram 1993 -- 1999 83 Vyjayantimala Bali 1993 -- 1999 84 -- B.B.
</item 9>

<item 10>
List of nominated members of Rajya Sabha
Sr. No . Image Name Tenure -- Alladi Krishnaswamy Iyer 1952 -- 1953 Satyendranath Bose 1952 -- 1960 Prithviraj Kapoor 1952 -- 1960 -- Jagadisan Mohandas
Kumarappa 1952 -- 1954 5 -- Kalidas Nag 1952 -- 1954 6 Rukmini Devi Arundale 1952 -- 1962 7 -- N.R. Malkani 1952 -- 1962 8 -- Sahib Singh Sokhey 1952 -- 1956 9
-- Zakir Hussain 1952 -- 1962 10 -- Maithili Sharan Gupt 1952 -- 1964 11 -- Kakasaheb Kalelkar 1952 -- 1964 12 -- Radha Kumud Mukherjee 1952 -- 1958 13 P.V.
</item 10>
=== END ITEM id=5a550affcf5fc5ae ===
