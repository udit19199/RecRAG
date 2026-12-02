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

=== ITEM id=887cea835e5fa3a2 ===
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
Bachelor's degree
Honours degrees normally require 360 credits with a minimum of 90 at level 6 , while ordinary degrees need 300 credits with s minimum of 60 at level 6 .
Bachelor 's degrees in medicine , dentistry and veterinary science are at level 7 , with learning spanning levels 4 to 7 , and are not normally credit rated .
The Diploma of Higher Education is a level 5 ( second year of bachelor 's degree ) qualification and requires 240 credits , a minimum of 90 at level 5 ; The
Certificate of Higher Education is a level 4 ( first year of bachelor 's degree ) qualification and requires 120 credits , a minimum of 90 at level 4 . Other
qualifications at level 6 of the Framework for Higher Education Qualifications or the Regulated Qualifications Framework , such as graduate diplomas and
certificates , some BTEC Advanced Professional awards , diplomas and certificates , and the graduateship of the City & Guilds of London Institute are at the
same level as bachelor 's degrees , although not necessarily representing the same credit volume .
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
National Senior Certificate
Citizenship and Responsibility , this section teaches learners about their rights and their duties as citizens . Assessment ( edit ) There are three types of
subjects : General Subjects An end - of - year examination : 75 % of the total mark Portfolio ( Continuous Assessment ) : 25 % of the total mark Practical
Subjects An end - of - year examination : 50 % of the total mark Portfolio ( Continuous Assessment ) : 25 % of the total mark Practical component : 25 % of the
total mark Language Subjects An end - of - year examination : 50 % of the total mark Portfolio ( Continuous Assessment ) : 25 % of the total mark Oral
Examination : 25 % of the total mark Continuous Assessment ( CASS ) includes all the tests , examinations , tasks , activities , orals and projects done
throughout the year . Matric results are usually out of 400 marks .
</item 3>

<item 4>
National Senior Certificate
( Written reply to parliamentary question in 2011 ) `` The compensation applies to learners whose first language is neither English nor Afrikaans and who offer
an African language as their first language . They receive an additional 5 % on their non-language subjects . The measure was first introduced in 1999 by the
South African Certification Council . '' ( Written reply to parliamentary question in 2007 , ) Dr Sizwe Mabizela , Chairperson of Council , Umalusi has provided
further explanation : `` This is the most misunderstood concept in this country . In terms of the policy on language compensation , learners who offer an
African language as Home Language and do not offer Afrikaans or English as Home language qualify for a 5 % language compensation on the mark they have obtained
in a non-language subject .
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
Bachelor's degree
, M.Sc. and Ph. D . ) , but other classes may be required for an additional postgraduate diploma before such eligibility . Furthermore , all graduating students
are obliged to do the National Youth Service Corps ( NYSC ) requirement , which usually takes one year , after which they are eligible to pursue higher degrees
. The NYSC is a paramilitary service that involves students ' being posted to different parts of the country to serve in various capacities . Principal
objectives of the NYSC are to forge national cohesion , encourage students to apply their obtained knowledge to solving problems of rural Nigeria , and others .
The NYSC was established by law after the Nigerian Civil War . Polytechnical schools ( polytechnics ) in Nigeria are not considered universities . They are
mandated to educate technicians of high calibre ; they offer the OND ( ordinary national diploma ) and the HND ( higher national diploma ) . The polytechnics
focus very strongly on practical technical training . The B.Sc. and HND are compared in engineering circles but there are significant differences in training
philosophies . Honours degrees in Nigeria are differentiated only on the basis of performance .
</item 6>

<item 7>
National Senior Certificate
Life Orientation is a broad - learning subject that covers non-academic skills needed in everyday life . Life Orientation is examined , marked and moderated
internally and comprises the following sections : World of Work , helping learners find guidance in their choice of career and prepare them for the working
world Health Education , this sections includes sex education , HIV / Aids talks , pregnancy , etc . Physical Education , involves physical exercise and
training , it is done on a separate basis but eventually forms part of the Life Orientation mark Religious Education , each South African school decides which
religion to adhere to ( as according to the South African schools act ) , learners may be exempted from these classes . In practice this means that learners may
be exempted from , example , the Bible Studies class , but are compelled to attend the Religious Studies class ( which deals with all religions as a study ) .
Citizenship and Responsibility , this section teaches learners about their rights and their duties as citizens .
</item 7>

<item 8>
Bachelor's degree
Honours degrees in Nigeria are differentiated only on the basis of performance . Honours degrees include the first - class degree , second - class degrees (
upper and lower ) and the third - class degree , but not the pass . All university students must do an independent research project which applies the knowledge
obtained during the previous years of study . The project work must be submitted in the semester before graduation and usually takes a significant number of
points . Further course work is not precluded during the project work , but the courses are fewer and are at an advanced level . Project work is orally defended
before the faculty and before peers . In the sciences and engineering a demonstration of the project is usually required . The exceptions are theoretical work ,
for which a media project is required . South Africa ( edit ) In South Africa , an honours degree is an additional postgraduate qualification in the same area
as the undergraduate major , and requires at least one further year of study as well as a research report .
</item 8>

<item 9>
Bar examination
This exam is composed of three parts : Criminal Law , Criminal Procedural Law and Law of Criminal Enforcement Civil Law , Civil Procedural Law and Business Law
Constitutional Law , Administrative Law , Labor Law , Social Security Law and Law of the European Union . After passing these exams the candidate can practice
law as an attorney - at - law / barrister or as a secretary / judge at the court or as a prosecutor at the public prosecutor 's office or in - house legal
counsel or may operate individually at any field of law . Ireland ( edit ) The bar exams in Ireland are the preserve of the Honorable Society of King 's Inns ,
which runs a series of fourteen exams over ten weeks , from March to June each year , for those enrolled as students in its one - year Barrister - at - Law
degree course . These exams cover such skills as advocacy , research and opinion writing , consulting with clients , negotiation , drafting of legal documents
and knowledge of civil and criminal procedure . For those who fail to meet the requisite 50 % pass mark , repeats are held in the following August and September
.
</item 9>

<item 10>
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
</item 10>

<item 11>
National Senior Certificate
The IEB operates on a national level catering primarily for independent schools . Contents ( hide ) 1 Subject requirements 1.1 Group A : Fundamentals (
Compulsory ) 1.2 Group B : Electives 2 Life Orientation 3 Assessment 4 Level system ( 1 to 7 ) 5 The 5 % language compensation 6 University entrance 7 See also
8 References 9 External links Subject requirements. ( edit ) Learners study at least 7 subjects - 4 compulsory and at least 3 electives . All subjects are
written on one grade only and are no longer written on Higher or Standard Grade . Not all schools offer the full range of Elective subjects listed here . Each
school may offer subjects specific to its academic orientation . For example , Agriculture Schools offer the agriculture - orientated subjects whereas technical
Schools offer the practical and mechanical - orientated subjects.
</item 11>

<item 12>
Bar examination
To be called to the Singaporean Bar , all law graduates must complete the following : Sit for , and pass the Singapore Bar Examinations ( Part B) . Completed a
six - month training contract known as the Practice Training Contract with a local law firm , or practice . Subject to an order from Court , legal trainees who
have completed at least three months of their Practice Training Contract , as well as sat for and passed the Singapore Bar Examinations ( Part B ) , are able to
seek partial admission to the Bar . By applying to the Court to be part - called , candidates are granted the right to appear before the Court in specific
circumstances . In addition , all law graduates of non-Singaporean university must complete the following additional requirements : Sit for , and pass the
Singapore Bar Examinations ( Part A ) . The five subjects which are offered in this exam are , Administrative and Constitutional Law , Company Law , Criminal
Law , Evidence , and Land Law . All foreign university graduates are required to pass this exam to prove competence in Singaporean law . Part A of the Bar
Examinations are administered by SILE as well .
</item 12>

<item 13>
Bachelor's degree
The requirements in either case usually require completion of particular honors seminars , independent research at a level higher than usually required ( often
with greater personal supervision by faculty than usual ) , and a written honors thesis in the major subject . Many universities and colleges in the United
States award bachelor 's degrees with Latin honors , usually ( in ascending order ) cum laude ( `` with honor / praise '' ) , magna cum laude ( `` with great
honor / praise '' ) , summa cum laude ( `` with highest honor / praise '' ) , and the occasionally seen maxima cum laude ( `` with maximal honor / praise '' ) .
Requirements for such notations of honors generally include minimum grade point averages ( GPA ) , with the highest average required for the summa distinction (
or maxima , when that distinction is present ) . In the case of some schools , such as Bates College , Colby College , Middlebury College , Guilford College ,
Franklin College Switzerland , and larger universities like the University of Virginia , Princeton University , North Carolina State University , University of
Massachusetts Amherst , a senior thesis for degrees in the humanities or laboratory research for natural science ( and sometimes social science ) degrees is
also required .
</item 13>

<item 14>
National Senior Certificate
To study for a bachelor 's degree at a South African university requires that the applicant has at least an NSC endorsed by Umalusi , with a pass of 30 % in the
chosen university 's language of learning and teaching , as well as a level 4 or higher in the following list of designated , 19 - credit subjects : Accounting
Agricultural Sciences Business Studies Dramatic Arts Economics Engineering Graphics and Design Geography History Consumer Studies Information Technology
Languages ( one language of learning and teaching at a higher education institution and two other recognised language subjects ) Life Sciences Mathematics
Mathematical Literacy Music Physical Sciences Religion Studies Visual Arts See also ( edit ) High school # South Africa Matriculation in South Africa
Independent Examinations Board References ( edit ) Jump up ^ SOUTH AFRICAN NATIONAL ASSEMBLY : QUESTION 757 , DATE OF PUBLICATION OF INTERNAL QUESTION PAPER :
11 / 03 / 2011 ( INTERNAL QUESTION PAPER : 06 / 2011 ) Jump up ^ SOUTH AFRICAN NATIONAL ASSEMBLY : WRITTEN REPLY TO QUESTION 469 , DATE OF PUBLICATION IN
INTERNAL QUESTION PAPER : 26 - 03 - 2007 ( INTERNAL QUESTION PAPER NO.
</item 14>

<item 15>
National Senior Certificate
There are three pass levels , each with different pass requirements. First is a pass with Higher certificate , one must obtain 40 % in home language , 40 % in
two other subjects and must obtain 30 % in three other subjects . A learner who passed matric with higher certificate level , can not enroll for a University
Degree nor a Diploma at an institute of higher learning . The mean mark in any subject is usually about 55 . Only a small proportion of candidates score an ' A
' in any subject ( from as little as 2 % to a maximum of about 10 % in subjects taken by highly select groups . ) A further 8 -- 15 % are likely to gain a ' B '
and about 20 -- 25 % achieve a ' C ' grade . The National Senior Certificate is a group certificate and records an aggregate mark . The Department of Basic
Education has responsibility for general educational policy to be implemented by nine provincial education departments and private providers such as the
Independent Examinations Board ( IEB ) . There are nine provincial examination boards and three independent boards , of which the IEB is the biggest . The IEB
operates on a national level catering primarily for independent schools .
</item 15>

<item 16>
National Senior Certificate
For example a learner who obtains a mark of zero ( 0 ) out of 300 will obtain 5 % of zero ( which is zero ) for language compensation ; a learner who obtains 10
out of 300 will receive 5 % of 10 , which is 0 , 5 marks , for language compensation ; a learner who obtains 100 out of 300 marks will obtain an additional 5
marks for language compensation . '' This kind of compensation has some impact on pass rates , but does provide significant impact at the upper end of the scale
, affecting those applying for admission to university . For example , a qualifying learner obtaining 95 % would receive 95 x 1.05 = 99.75 % ( which rounds to
100 % ) . A learner obtaining 40 % would receive 40 x 1.05 = 42.0 % . University entrance ( edit ) In addition to minimum grades required in each subject ,
universities either set their own entrance tests and / or use the National Benchmark Tests ( NBT ) .
</item 16>

<item 17>
Bachelor's degree
In cases of poor performance , the time limit is double the standard amount of time . For example , one may not study for more than 10 years for a five - year
course . Students are normally asked to leave if they must take longer . Nigerian universities offer B.Sc. , B. Tech. ( usually from Universities of Technology
) , B. Arch . ( six years ) , and other specialized undergraduate degrees , such as B. Eng . Science undergraduate degrees may require six months or a semester
dedicated to SIWES ( Students Industrial Work Experience Scheme ) but it is usually mandatory for all engineering degrees . A semester for project work / thesis
is required , not excluding course work , during the bachelor thesis in the final year . The classifications of degrees : first - class , second - class ( upper
and lower ) , third - class ( with honours ; i.e. , B.Sc . ( Hons ) ) and a pass ( no honours ) . First - and second - class graduates are immediately eligible
for advanced postgraduate degrees ( i.e. , M.Sc. and Ph. D . )
</item 17>

<item 18>
National Senior Certificate
: 10 - 2007 ) Jump up ^ Politicsweb , 3 January 2011 , `` Umalusi explains matric mark adjustments '' , Dr Sizwe Mabizela , 03 January 2011 Jump up ^
http://nbt.ac.za/ About NBT Retrieved 21 March 2011 Jump up ^ http://wced.pgwc.gov.za/circulars/circulars08/e33_08.html External links ( edit ) Department of
Education official site IEB official site Retrieved from `` https://en.wikipedia.org/w/index.php?title=National_Senior_Certificate&oldid=837110357 '' Categories
: Education in South Africa Secondary school qualifications Hidden categories : Articles needing additional references from April 2010 All articles needing
additional references Talk Contents About Wikipedia Add links This page was last edited on 18 April 2018 , at 19 : 39 . About Wikipedia
</item 18>

<item 19>
Bar examination
Criminal law , employment law , constitution law , administrative law , and tax law . Civil procedure law , bankruptcy and business reorganization law , and the
system of the court of justice . And Criminal procedure law , human rights , and law on the evidence . Each part has 10 essay questions . The pass mark is 50 .
The parts 1 - 2 are usually taken in October and the rest are usually taken in March . One does not need to pass all four parts in one year . After passing all
the written exams , there is an oral exam . Around 10,000 bar students sit the exam each year . In 2013 , 1,231 students were called to the bar , 111 of whom
did it in only one year . Quite confusingly with international norms , students called to the bar are referred to as netibandit ( เนติบัณฑิต ) , which gets
translated into English as Barrister - at - Law . The Thai legal profession , however , is a fused one and those with lawyer licenses are able to practice both
as barristers and solicitors in the British / Commonwealth sense .
</item 19>

<item 20>
Bar examination
Part A of the Bar Examinations are administered by SILE as well . All foreign university graduates are also required to complete an additional six - month
training known as the Relevant Legal Training , to prove practical competence with a local law firm , or practice . Both the Relevant Legal Training , and the
Singapore Bar Examinations ( Part A ) must be completed by a candidate before said candidate is allowed to commence either their Practice Training Contract , or
sit for the Singapore Bar Examinations ( Part B) . South Africa ( edit ) See Legal education : South Africa . Thailand ( edit ) In Thailand , the bar
examination is different from the lawyer licence . To practice law as a lawyer , i.e. to speak in the court , one must pass a lawyer licence examination and
does not need to be called to the bar . People take the bar examination to become qualified to take a judge or public prosecutor examination . To be called to
the bar , one must pass the written exams consisting of four parts as follows . Civil and commercial law , intellectual property law , and international trade
law . Criminal law , employment law , constitution law , administrative law , and tax law .
</item 20>
=== END ITEM id=887cea835e5fa3a2 ===

=== ITEM id=335a6522684b0c01 ===
Gold sentences and facts:
Sentence 0: The music video for `` Total Eclipse of the Heart '' was directed by Russell Mulcahy and was filmed on location at the Holloway Sanatorium , a large Victorian Gothic hospital near Virginia Water , Surrey , England . The video features Bonnie Tyler clad in white , dreaming or fantasizing about her students in a boys ' boarding school . Young men are seen dancing and participating in various school activities and singing in a choir .
  Fact 0.0: The music video for 'Total Eclipse of the Heart' was directed by Russell Mulcahy.
  Fact 0.1: The music video for 'Total Eclipse of the Heart' was filmed on location at the Holloway Sanatorium.
  Fact 0.2: The Holloway Sanatorium is a large Victorian Gothic hospital.
  Fact 0.3: The Holloway Sanatorium is near Virginia Water, Surrey, England.
  Fact 0.4: The music video features Bonnie Tyler.
  Fact 0.5: In the music video, Bonnie Tyler is clad in white.
  Fact 0.6: In the music video, Bonnie Tyler is dreaming or fantasizing about her students in a boys' boarding school.
  Fact 0.7: In the music video, young men are seen dancing.
  Fact 0.8: In the music video, young men are seen participating in various school activities.
  Fact 0.9: In the music video, young men are seen singing in a choir.

Retrieved items:
<item 1>
Total Eclipse of the Heart
Young men are seen dancing and participating in various school activities and singing in a choir . A long - running urban legend is that the boy who appears
throughout the video and who shakes Tyler 's hand at the end is former Italian footballer Gianfranco Zola . In a 2012 interview , Zola confirmed that he did not
appear in the video . Live performances ( edit ) Since the song 's release , Tyler performs `` Total Eclipse of the Heart '' in every concert she performs . ``
I sing it much better now than I used to , '' she told The Huffington Post . `` I think my voice is probably not as husky as it was , I think it 's mellowed a
bit . '' The song was performed at the 26th Annual Grammy Awards , held at the Shrine Auditorium , Los Angeles , on 28 February 1984 . Tyler performed a brief ,
live performance of this song on a Royal Caribbean cruise during the solar eclipse of 21 August 2017 . Live recordings of Tyler performing the song have been
released on her live albums Bonnie Tyler Live ( 2006 ) and Live in Germany 1993 ( 2011 ) .
</item 1>

<item 2>
Total Eclipse of the Heart
He also hand - picked the recording band for the song . `` Total Eclipse of the Heart '' had to be shortened for radio play . Tyler did not believe that the
song was radio - friendly at its full length ; the song was reduced from seven minutes and two seconds to four minutes and thirty seconds . The power ballad
remains Tyler 's most successful song , peaking at No. 1 in the United States , South Africa , Australia , New Zealand , Canada and the United Kingdom . At its
peak , it sold 60,000 copies per day , and approximately 6 million copies in total . It won the Variety Club award in the UK for best single of 1983 . The song
also made number 82 of VH1 's top 100 love songs . `` Total Eclipse of the Heart '' A sample of `` Total Eclipse of the Heart '' , performed by Bonnie Tyler .
Problems playing this file ? See media help . Tyler told Record Mirror that she thought the song was about `` someone who wants to love so badly she 's lying
there in complete darkness . ''
</item 2>

<item 3>
Total Eclipse of the Heart
; the singer who performed for this re-dub was Scott 's friend Felisha Noble using the pseudonym Persephone Maewyn . The video is still viewable on Funny or Die
's website , where it has received over 100,000 views , qualifying it for `` Immortal '' status since April 2012 . In 2010 , Tyler appeared in an advertisement
for MasterCard , performing a short parody of the song with its noted new lyric `` Turn around , Neville . '' She performed the original song in a similar
advertisement for Westpac in 2012 . Warby Parker produced a parody video in anticipation of the solar eclipse of August 21 , 2017 . See also ( edit ) 1983 in
British music List of best - selling singles List of Billboard Hot 100 number - one singles of 1983 List of number - one singles of 1983 ( Australia ) List of
number - one singles of 1983 ( Canada ) List of number - one singles of 1983 ( Ireland ) List of number - one singles in 1983 ( New Zealand ) References ( edit
) ^ Jump up to : `` Tyler releases new Total Eclipse '' .
</item 3>

<item 4>
Total Eclipse of the Heart
Donald A. Guarisco , also from AllMusic , retrospectively reviewed Faster Than the Speed of Night , and noted the song as an `` epic ballad , '' describing the
whole album as `` rock at its most melodramatic . '' Jim Beviglia from American Songwriter said that Tyler 's raspy vocals helped to legitimize the `` melodrama
inherent in the lyrics , '' and described the song as a `` garment - rending , chest - beating ( and ) emotionally exhausting ballad '' that suits the throes of
a turbulent relationship . Music video ( edit ) Holloway Sanatorium steps , which feature in the video The music video for `` Total Eclipse of the Heart '' was
directed by Russell Mulcahy and was filmed on location at the Holloway Sanatorium , a large Victorian Gothic hospital near Virginia Water , Surrey , England .
The video features Bonnie Tyler clad in white , dreaming or fantasizing about her students in a boys ' boarding school . Young men are seen dancing and
participating in various school activities and singing in a choir .
</item 4>

<item 5>
Total Eclipse of the Heart
The song would have been released as the album 's second single but was cancelled due to their The Love Tour conflicts , though a promo release still reached
No. 5 on the radio charts in the Philippines . Three official remixes have been made for their version as well as a remix done by Jim Steinman , which was
ultimately rejected by the record label but has surfaced on the Internet . The song was released as promotional single on 2007 . Yuridia version ( edit )
Mexican singer Yuridia covered the song in Spanish as `` Eclipse Total del Amor '' from her second studio album Habla El Corazón in 2006 . The single peaked at
number 36 on the Billboard Latin Pop Songs chart . Parody versions ( edit ) A parody of the song and music video were published in 2009 , in what the fans and
makers call a `` literal video version '' , which is a type of video that replaces the original song lyrics with humorous lyrics describing the images in the
video . Time magazine listed it as the 6th best viral video of 2009 . This was also the 6th literal video produced by professional video editor David A. Scott
Jr.
</item 5>

<item 6>
Total Eclipse of the Heart
Jump up ^ Wilson , Jess ( 20 March 2015 ) . `` Solar Eclipse : Spotify reveals streaming of Bonnie Tyler 's Total Eclipse of the Heart is up 214 per cent '' .
Daily Mirror . Retrieved 2 April 2015 . Jump up ^ Caulfield , Keith ( 21 August 2017 ) . `` ' Total Eclipse of the Heart ' Sales Rise More Than 500 % '' .
Billboard . Retrieved 21 August 2017 . Jump up ^ Pelletiere , Nicole ( 21 August 2017 ) . `` ' Total Eclipse of the Heart ' hits no . 1 on iTunes for solar
eclipse '' . ABC News . Retrieved 22 August 2017 . Jump up ^ Bruner , Raisa ( 16 August 2017 ) . `` Bonnie Tyler Will Sing ' Total Eclipse of the Heart ' During
the Actual Eclipse '' . Time . Retrieved 17 August 2017 . Jump up ^ Balfe , John ( 12 August 2014 ) . `` 80s Power Ballad queen Bonnie Tyler announced for
Electric Picnic '' . entertainment.ie .
</item 6>

<item 7>
Total Eclipse of the Heart
( Sunset Strippers Verse Club Mix ) `` Total Eclipse of the Heart '' ( Sunset Strippers Dub Mix ) `` Total Eclipse of the Heart '' ( Sunset Strippers Radio Edit
) Cover versions and impact in Mainstream Media ( edit ) In a 2013 UK survey , the song came first in a list of most popular songs to sing in the shower , above
songs by Justin Bieber , Robbie Williams , One Direction and Elton John . In 2015 the song was voted by the British public as the nation 's third favourite
1980s number one in a poll for ITV . `` Total Eclipse of the Heart '' received substantial media attention during the solar eclipse of March 20 , 2015 . Tyler
's version received a 214 % increase of Spotify streams throughout the day . A similar impact was experienced during the solar eclipse of August 21 , 2017 ,
when Nielsen Music reported a 503 % increase in record sales . Around that time , the song hit number one on the iTunes chart .
</item 7>

<item 8>
Total Eclipse of the Heart
Steinman said in an interview with Playbill : with ' Total Eclipse of the Heart ' , I was trying to come up with a love song and I remembered I actually wrote
that to be a vampire love song . Its original title was ' Vampires in Love ' because I was working on a musical of Nosferatu , the other great vampire story .
If anyone listens to the lyrics , they 're really like vampire lines . It 's all about the darkness , the power of darkness and love 's place in the dark ... He
also told People magazine that he thought Tyler sounded like John Fogerty , and wrote the song `` to be a showpiece for her voice . '' Tyler described the song
as `` a challenge ( to sing ) , '' stating that she `` ( does n't ) like songs that anybody can sing . I like songs that need a lot of energy . '' After
Steinman presented her with the song she told The Times , `` I just had shivers right up my spine ... I could n't wait to actually get in and record it . ''
</item 8>

<item 9>
Total Eclipse of the Heart
230 . Jump up ^ Scott , David ( 16 April 2011 ) . `` Total Eclipse of the Heart : Literal Video Version '' . Retrieved 26 August 2017 . Jump up ^ Benedictus ,
Leo ( 21 April 2010 ) . `` A word on our sponsors : Total eclipse of the card '' . The Guardian . Retrieved 20 August 2014 . Jump up ^ `` Westpac brings in
Bonnie Tyler to sing at couple 's fantasy wedding '' . mUmBRELLA. 21 November 2012 . Retrieved 22 August 2014 . Jump up ^ Matthewson , Samantha ( 1 August 2017
) . `` This ' Total Eclipse of the Heart ' Parody Video for the 2017 Solar Eclipse Is Just Awesome '' . Space.com . Retrieved 3 August 2017 .
</item 9>

<item 10>
Total Eclipse of the Heart
Total Eclipse of the Heart - wikipedia Total Eclipse of the Heart Jump to : navigation , search For the episode of `` The Vampire Diaries '' , see Total Eclipse
of the Heart ( The Vampire Diaries ) . `` Total Eclipse of the Heart '' Artwork for UK and some European releases Single by Bonnie Tyler from the album Faster
Than the Speed of Night B - side `` Take Me Back '' ( UK ) `` Straight from the Heart '' ( US ) Released Format 7 '' 12 '' CD Length 6 : 59 ( album version ) 5
: 53 ( 2013 re-recording for the album Rocks and Honey ) 5 : 32 ( music video version ) 4 : 35 ( 2011 single version ) 4 : 30 ( single version ) 3 : 49 ( 2005
re-recording for the album Wings ) Label Columbia Songwriter ( s ) Jim Steinman Producer ( s ) Jim Steinman Bonnie Tyler singles chronology `` Sayonara Tokyo ''
( 1981 ) `` Total Eclipse of the Heart '' ( 1983 ) `` Take Me Back '' ( 1983 ) `` Sayonara Tokyo '' ( 1981 ) `` Total Eclipse of the Heart
</item 10>
=== END ITEM id=335a6522684b0c01 ===

=== ITEM id=1445a1429cedb454 ===
Gold sentences and facts:
Sentence 0: The Rescuers is a 1977 American animated comedy-drama adventure film produced by Walt Disney Productions and first released on June 22, 1977, by Buena Vista Distribution.
  Fact 0.0: The Rescuers is a 1977 film.
  Fact 0.1: The Rescuers is an American animated film.
  Fact 0.2: The Rescuers is a comedy-drama adventure film.
  Fact 0.3: The Rescuers was produced by Walt Disney Productions.
  Fact 0.4: The Rescuers was first released on June 22, 1977.
  Fact 0.5: The Rescuers was first released by Buena Vista Distribution.
Sentence 1: The Muppets is a 2011 American musical comedy film and the seventh theatrical film featuring the Muppets.
  Fact 1.0: The Muppets is a 2011 film.
  Fact 1.1: The Muppets is an American film.
  Fact 1.2: The Muppets is a musical comedy film.
  Fact 1.3: The Muppets is the seventh theatrical film featuring the Muppets.

Retrieved items:
<item 1>
Pinocchio (1957 TV-musical)
Pinocchio, a 1957 television production of "Pinocchio", is a live (and live-action) musical version starring Mickey Rooney in the title role of the puppet who
wishes to become a real boy.

 Based on the novel by Carlo Collodi which also inspired the classic Walt Disney animated film, this version featured a now-forgotten new score by Alec Wilder
and William Engvick.

 It was telecast once on NBC as a television special, and, as far as is known, never rebroadcast by NBC, or even restaged with a different cast as was Rodgers
and Hammerstein's "Cinderella".

 Nor has it ever been issued on VHS or DVD.

 Other notable actors who appeared in the special included Walter Slezak (as Geppetto), Fran Allison (as the Blue Fairy), Martyn Green (as the Fox), Jerry
Colonna (as a Ringmaster), and Stubby Kaye as a Town Crier, a role he repeated in Wilder and Engvick's 1958 television musical, "Hansel and Gretel".

 "Pinocchio" was directed by noted Broadway choreographer Hanya Holm.
</item 1>

<item 2>
Muppets Most Wanted (soundtrack)
Muppets Most Wanted: An Original Walt Disney Records Soundtrack is a soundtrack album released by Walt Disney Records on March 18, 2014 for the musical comedy
film "Muppets Most Wanted".

 The soundtrack features six original songs, two re-recordings of popular Muppet songs ("The Muppet Show Theme" and "Together Again"), three cover versions of
existing songs (Allen Toussaint's "Working in the Coal Mine", Maroon 5's "Moves Like Jagger", and Los del Río's "Macarena (Bayside Boys Mix)"), an orchestral
suite by Christophe Beck, five demos by Bret McKenzie, and eight dialogue tracks.
</item 2>

<item 3>
The Muppets (soundtrack)
The Muppets: An Original Walt Disney Records Soundtrack is a soundtrack album released by Walt Disney Records on November 22, 2011 for the musical comedy film
"The Muppets".

 The soundtrack features five original songs, four re-recordings and remasterings of popular Muppet songs ("The Muppet Show Theme", "Rainbow Connection", and
"Mah Nà Mah Nà"), two cover versions of existing songs (Cee Lo Green's "Forget You" and Nirvana's "Smells Like Teen Spirit"), two standalone songs (Paul Simon's
"Me and Julio Down by the Schoolyard" and Starship's "We Built This City"), and fifteen dialogue tracks.

 It also features the song "Man or Muppet", which won the Academy Award for Best Original Song.

 The soundtrack was also nominated for Best Compilation Soundtrack for Visual Media at the 55th Grammy Awards.
</item 3>

<item 4>
List of Walt Disney Pictures films
This is a list of films released theatrically under the Walt Disney Pictures banner (known as that since 1983, with "Never Cry Wolf" as its first release) and
films released before that under the former name of the parent company, Walt Disney Productions (1929–1983).

 Most films listed here were distributed in the United States by the company's distribution division, Walt Disney Studios Motion Pictures (formerly known as
Buena Vista Distribution Company [1953–1987] and Buena Vista Pictures Distribution [1987–2007]).

 The Disney features produced before "Peter Pan" (1953) were originally distributed by RKO Radio Pictures, and are now distributed by Walt Disney Studios Motion
Pictures.
</item 4>

<item 5>
Disney Renaissance
In the history of The Walt Disney Company, the Disney Renaissance refers to the era from 1989 to 1999 during which Walt Disney Feature Animation (renamed Walt
Disney Animation Studios in 2006) experienced a creative resurgence in producing successful animated films based on well-known stories, which restored public
and critical interest in The Walt Disney Company as a whole.

 During this era, the studio produced and released ten animated films: "The Little Mermaid" (1989), "The Rescuers Down Under" (1990), "Beauty and the Beast"
(1991), "Aladdin" (1992), "The Lion King" (1994), "Pocahontas" (1995), "The Hunchback of Notre Dame" (1996), "Hercules" (1997), "Mulan" (1998) and "Tarzan"
(1999).
</item 5>

<item 6>
Winnie the Pooh (2011 film)
Winnie the Pooh is a 2011 American animated buddy musical comedy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 51st Disney animated feature film.

 Inspired by A. A. Milne's stories of the same name, the film is part of Disney's "Winnie the Pooh" franchise, the fifth theatrical "Winnie the Pooh" film
released, and Walt Disney Animation Studios' second adaptation of "Winnie-the-Pooh" stories.

 Jim Cummings reprises his vocal roles as Winnie the Pooh and Tigger, while series newcomers Travis Oates, Tom Kenny, Craig Ferguson, Bud Luckey, and Kristen
Anderson-Lopez provide the voices of Piglet, Rabbit, Owl, Eeyore, and Kanga, respectively.

 In the film, the aforementioned residents of the Hundred Acre Wood embark on a quest to save Christopher Robin from an imaginary culprit while Pooh deals with
a hunger for honey.
</item 6>

<item 7>
Pinocchio (1940 film)
Pinocchio is a 1940 American animated musical fantasy film produced by Walt Disney Productions and based on the Italian children's novel "The Adventures of
Pinocchio" by Carlo Collodi.

 It was the second animated feature film produced by Disney, made after the success of "Snow White and the Seven Dwarfs" (1937).
</item 7>

<item 8>
The Rescuers Down Under
The Rescuers Down Under is a 1990 American animated comedy-drama adventure film produced by Walt Disney Feature Animation and released by Walt Disney Pictures
on November 16, 1990.

 The 29th Disney animated feature film, the film is the sequel to the 1977 animated film "The Rescuers", which was based on the novels of Margery Sharp.

 Set in the Australian Outback, the film centers on Bernard and Bianca traveling to Australia to save a boy named Cody from a villainous poacher in pursuit of
an endangered bird of prey.
</item 8>

<item 9>
Meet the Robinsons
Meet the Robinsons is a 2007 American computer-animated science fiction comedy film produced by Walt Disney Animation Studios and released by Walt Disney
Pictures on March 30, 2007.

 The 47th Disney animated feature film, it was released in standard and Disney Digital 3-D versions.

 The film is loosely based on characters from the children's book "A Day with Wilbur Robinson", by William Joyce.

 The voice cast includes Jordan Fry, Wesley Singerman, Harland Williams, Tom Kenny, Steve Anderson, Laurie Metcalf, Adam West, Tom Selleck, and Angela Bassett.

 It was the first film released after John Lasseter became chief creative officer of Walt Disney Animation Studios.
</item 9>

<item 10>
The Muppets at Walt Disney World
The Muppets at Walt Disney World is a television special starring Jim Henson's Muppets at Walt Disney World in Lake Buena Vista, Florida.

 The special aired on NBC as part of "The Magical World of Disney" on May 6, 1990, and turned out to be the last Muppets special that Henson would work on (he
would die 10 days following its airing, on May 16).
</item 10>

<item 11>
The Rescuers
The Rescuers is a 1977 American animated comedy-drama adventure film produced by Walt Disney Productions and first released on June 22, 1977, by Buena Vista
Distribution.

 The 23rd Disney animated feature film, the film is about the Rescue Aid Society, an international mouse organization headquartered in New York City and
shadowing the United Nations, dedicated to helping abduction victims around the world at large.

 Two of these mice, jittery janitor Bernard (Bob Newhart) and his co-agent, the elegant Miss Bianca (Eva Gabor), set out to rescue Penny (Michelle Stacy), an
orphan girl being held prisoner in the Devil's Bayou by treasure huntress Madame Medusa (Geraldine Page).
</item 11>

<item 12>
Mickey's Christmas Carol
Mickey's Christmas Carol is a 1983 American animated featurette produced by Walt Disney Productions and released by Buena Vista Distribution.

 It was directed and produced by Burny Mattinson.

 The cartoon is an adaptation of Charles Dickens' "A Christmas Carol", starring Scrooge McDuck as Ebenezer Scrooge.

 Many other Disney characters, primarily from the Mickey Mouse universe, "Robin Hood", and "The Adventures of Ichabod and Mr. Toad", were cast throughout the
film.
</item 12>

<item 13>
Mickey Mouse
Mickey Mouse is a funny animal cartoon character and the official mascot of The Walt Disney Company.

 He was created by Walt Disney and Ub Iwerks at the Walt Disney Studios in 1928.

 An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey has become one of the world's most recognizable
characters.
</item 13>

<item 14>
Muppet Treasure Island
Muppet Treasure Island is a 1996 American musical adventure comedy film based on Robert Louis Stevenson's "Treasure Island".

 It is the fifth feature film to star The Muppets, and was directed by Brian Henson.
</item 14>

<item 15>
List of The Muppets productions
This is a list of productions based on The Muppets characters and franchise, including films, television series and specials, and other media.

 The franchise's main work is "The Muppet Show", a syndicated television series which ran from 1976 to 1981.

 The franchise includes eight feature films; "The Muppet Movie", "The Great Muppet Caper", "The Muppets Take Manhattan", "The Muppet Christmas Carol", "Muppet
Treasure Island", "Muppets from Space", "The Muppets", and "Muppets Most Wanted".

 The franchise also includes other series such as "Muppets Tonight" and "The Muppets".
</item 15>

<item 16>
Get a Horse!
Get a Horse!

 is a 2013 American 3D animated slapstick comedy short film, produced by Walt Disney Animation Studios.

 Combining black-and-white hand-drawn animation and color CGI animation, the short features the characters of the late 1920s "Mickey Mouse" cartoons, and
features archival recordings of Walt Disney in his posthumous role as Mickey Mouse.

 It is the first original Mickey Mouse theatrical animated short since "Runaway Brain" (1995), and the first appearance of Oswald the Lucky Rabbit in a Disney
animated production in 85 years.
</item 16>

<item 17>
Wreck-It Ralph
Wreck-It Ralph is a 2012 American 3D computer-animated fantasy-comedy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 52nd Disney animated feature film.

 The film was directed by Rich Moore, who has directed episodes of "The Simpsons" and "Futurama", and the screenplay was written by Phil Johnston and Jennifer
Lee from a story by Moore, Johnston, and Jim Reardon.

 John Lasseter served as the executive producer.

 The film features the voices of John C. Reilly, Sarah Silverman, Jack McBrayer, and Jane Lynch.

 The film tells the story of the eponymous arcade game villain who rebels against his role and dreams of becoming a hero.

 He travels between games in the arcade and ultimately must eliminate a dire threat that could affect the entire arcade and one that Ralph himself
unintentionally started.
</item 17>

<item 18>
The Muppets (film)
The Muppets is a 2011 American musical comedy film and the seventh theatrical film featuring the Muppets.

 The film is directed by James Bobin, written by Jason Segel and Nicholas Stoller, produced by David Hoberman and Todd Lieberman, and stars Segel, Amy Adams,
Chris Cooper and Rashida Jones, as well as Muppet performers Steve Whitmire, Eric Jacobson, Dave Goelz, Bill Barretta, David Rudman, Matt Vogel, and Peter Linz.

 Bret McKenzie served as music supervisor, writing four of the film's five original songs, and Christophe Beck composed the film's score.

 In "The Muppets", devoted fan Walter, his brother Gary, and Gary's girlfriend Mary help Kermit the Frog reunite the disbanded Muppets, as they must raise $10
million to save the Muppet Theater from Tex Richman, a businessman who plans to demolish the studio to drill for oil.
</item 18>

<item 19>
Eva Gabor
Eva Gabor ( ; February 11, 1919 – July 4, 1995) was a Hungarian-born American actress, comedian, singer and socialite.

 She was widely known for her role on the 1965–71 television sitcom "Green Acres" as Lisa Douglas, the wife of Eddie Albert's character, Oliver Wendell Douglas.

 She voiced "Duchess" in the 1970 Disney film "The Aristocats", and Miss Bianca in Disney’s "The Rescuers" and "The Rescuers Down Under".

 Gabor was successful as an actress in film, on Broadway and on television.

 She was also a successful businessperson, marketing wigs, clothing and beauty products.

 Her elder sisters, Zsa Zsa and Magda Gabor, were also actresses and socialites.
</item 19>

<item 20>
Bambi
Bambi is a 1942 American animated film directed by David Hand (supervising a team of sequence directors), produced by Walt Disney and based on the book "Bambi,
a Life in the Woods" by Austrian author Felix Salten.

 The film was released by RKO Radio Pictures on August 13, 1942, and is the fifth Disney animated feature film.
</item 20>
=== END ITEM id=1445a1429cedb454 ===

=== ITEM id=0b51dfee3b298852 ===
Gold sentences and facts:
Sentence 0: William Somerset Maugham CH ( ; 25 January 1874 – 16 December 1965), better known as W. Somerset Maugham, was a British playwright, novelist and short story writer.
  Fact 0.0: William Somerset Maugham was born 25 January 1874.
  Fact 0.1: William Somerset Maugham died 16 December 1965.
  Fact 0.2: William Somerset Maugham is better known as W. Somerset Maugham.
  Fact 0.3: William Somerset Maugham was British.
  Fact 0.4: William Somerset Maugham was a playwright.
  Fact 0.5: William Somerset Maugham was a novelist.
  Fact 0.6: William Somerset Maugham was a short story writer.
  Fact 0.7: William Somerset Maugham's name includes the post-nominal CH.
Sentence 1:  He was among the most popular writers of his era and reputedly the highest-paid author during the 1930s.
  Fact 1.0: W. Somerset Maugham was among the most popular writers of his era.
  Fact 1.1: W. Somerset Maugham was reputedly the highest-paid author during the 1930s.
Sentence 2: Thomas Merton, O.C.S.O. (January 31, 1915 – December 10, 1968) was an American Catholic writer, theologian and mystic.
  Fact 2.0: Thomas Merton, O.C.S.O., was born January 31, 1915.
  Fact 2.1: Thomas Merton died December 10, 1968.
  Fact 2.2: Thomas Merton was an American Catholic writer.
  Fact 2.3: Thomas Merton was a theologian.
  Fact 2.4: Thomas Merton was a mystic.
Sentence 3:  In 1949, he was ordained to the priesthood and given the name Father Louis.
  Fact 3.0: In 1949, Thomas Merton was ordained to the priesthood.
  Fact 3.1: Thomas Merton was given the name Father Louis.

Retrieved items:
<item 1>
Paul Burbridge
John Paul Burbridge was the Dean of Norwich in the latter part of the 20th century (1983-1995).

 Born on 21 May 1932, he was educated at The King's School, Canterbury and King's College, Cambridge, New College, Oxford, and Wells Theological College.

 After National Service with the Royal Artillery, he was ordained to a curacy at Eastbourne Parish Church in 1959.

 In 1962 he was appointed vicar choral and chamberlain at York Minster.

 He was appointed residentiary canon precentor at York Minster in 1966.

 In 1976 he was appointed Archdeacon of Richmond and canon residentiary at Ripon Cathedral, a post he held until his appointment as Dean of Norwich in 1983
(F.S.A).
</item 1>

<item 2>
Michael Yorke
Michael Leslie Yorke was an Anglican priest in the last decades of the 20th century and the first years of the 21st.

 He was born on 25 March 1939 and educated at Midhurst Grammar School and Magdalene College, Cambridge.

 Ordained in 1965 his first post was a curacy at Croydon Parish Church after which he served as Succentor, Precentor and Chaplain at Chelmsford Cathedral.

 Following this he was Rector of Hadstock, a Canon Residentiary at Chelmsford Cathedral, Vicar of St Margaret’s with St Nicholas, King’s Lynn and Provost of
Portsmouth Cathedral.

 In 1999 he became Dean of Lichfield, and is now in retirement as Dean Emeritus.
</item 2>

<item 3>
William H. Gass
William Howard Gass (born July 30, 1924) is an American novelist, short-story writer, essayist, critic, and former philosophy professor.

 He has written three novels, three collections of short stories, a collection of novellas, and seven volumes of essays, three of which have won National Book
Critics Circle Award prizes and one of which, "A Temple of Texts" (2006), won the Truman Capote Award for Literary Criticism.

 His 1995 novel "The Tunnel" received the American Book Award.

 His 2013 novel "Middle C" won the 2015 William Dean Howells Medal.
</item 3>

<item 4>
W. Somerset Maugham
William Somerset Maugham CH ( ; 25 January 1874 – 16 December 1965), better known as W. Somerset Maugham, was a British playwright, novelist and short story
writer.

 He was among the most popular writers of his era and reputedly the highest-paid author during the 1930s.
</item 4>

<item 5>
International Thomas Merton Society
The International Thomas Merton Society, founded in 1987, is a learned society which studies the works of American Catholic writer and mystic Thomas Merton.

 It sponsors conferences and co-publishes a journal, "The Merton Seasonal".

 The society and the Thomas Merton Center are located at Bellarmine University in Louisville, Kentucky, U.S.A.
</item 5>

<item 6>
The Razor's Edge (1946 film)
The Razor's Edge is the first film version of W. Somerset Maugham's 1944 novel of the same name.

 It was released in 1946 and stars Tyrone Power, Gene Tierney, John Payne, Anne Baxter, Clifton Webb, Herbert Marshall, with a supporting cast including Lucile
Watson, Frank Latimore and Elsa Lanchester.

 Marshall plays Somerset Maugham.

 The film was directed by Edmund Goulding.
</item 6>

<item 7>
Somerset Maugham Award
The Somerset Maugham Award is a British literary prize given each May by the Society of Authors.

 It is awarded to the best writer or writers of a book published in the past year who is under the age of 35.

 The prize was instituted in 1947 by William Somerset Maugham and thus bears his name.

 The award is to be spent on foreign travel.

 The total fund for each year is £12,000.
</item 7>

<item 8>
H. G. Wood
Herbert George Wood (2 September 1879 – 9 March 1963), best known as H. G. Wood was a British theologian and academic.

 He was a lecturer in the New Testament from 1910 to 1940 at Woodbrooke College.

 At the University of Birmingham, he was the first Edward Cadbury Professor of Theology, holding the chair from 1940 to 1946, and was also Dean of the Faculty
of Arts from 1943 to 1946.
</item 8>

<item 9>
Trio (film)
Trio (also known as W. Somerset Maugham's Trio) is a 1950 British anthology film based on three short stories by W. Somerset Maugham: "The Verger", "Mr.
Know-All" and "Sanatorium".

 Ken Annakin directed "The Verger" and "Mr. Know-All", while Harold French was responsible for "Sanatorium".
</item 9>

<item 10>
Adam Fox
Adam Fox (1883 – 1977), Canon, was the Dean of Divinity at Magdalen College, Oxford.

 He was one of the first members of the "Inklings", a literary group which also included C.S. Lewis and J.R.R. Tolkien.

 Between 1938 and 1942 he was Professor of Poetry.

 Later he became Canon of Westminster Abbey and he is buried there in Poet's Corner.

 He was also Warden (Headmaster) of the famous Radley College.
</item 10>

<item 11>
List of works about Thomas Merton
The following is a list of works about Thomas Merton, publications about Thomas Merton, the Trappist monk from Abbey of Gethsemani.

 The bibliography is organized into categories.

 A separate list of works by Thomas Merton is also available.
</item 11>

<item 12>
Michael Moorcock
Michael John Moorcock (born 18 December 1939) is an English writer, primarily of science fiction and fantasy, who has also published literary novels.

 He is best known for his novels about the character Elric of Melniboné, a seminal influence on the field of fantasy in the 1960s and 1970s.
</item 12>

<item 13>
Guildford Cathedral, designed by Edward Maufe and built 1936–1961 on land donated by Lord Onslow, is the Church of England Diocese of Guildford’s seat. Its
exterior features sculpture by notable mid-century artists. Dean Dianna Gwilliams leads its chapter; Lanesborough School is its choir school. Barry Rose
established its choir and daily sung worship, while organist Katherine Dienes is the first woman to hold a Church of England cathedral’s senior musical post.
The
</item 13>

<item 14>
Robert Calder (writer)
Robert Lorin Calder, a Canadian writer and professor, won the Governor General's Award for English-language non-fiction in 1989 for his "Willie: The Life of W.
Somerset Maugham", a biography based on extensive archival work and interviews with surviving associates of Maugham, in particular Alan Searle.

 Unlike Ted Morgan, who had obtained permission from Maugham's executors to publish from Maugham's letters in his biography (1980), Calder was refused
permission to do so by the Royal Literary Fund and had to rely on paraphrase in referencing Maugham's unpublished correspondence.
</item 14>

<item 15>
Thomas Merton Award
The Thomas Merton Award has been awarded since 1972 by the Thomas Merton Center for Peace and Social Justice in Pittsburgh, United States.

 It is named after Thomas Merton and is given annually to "national and international individuals struggling for justice."
</item 15>

<item 16>
Charles Leslie Wrenn
Charles Leslie Wrenn (1895–1969) was a British scholar.

 He became Rawlinson and Bosworth Professor of Anglo-Saxon at the University of Oxford in 1945, the successor in the chair of J.R.R. Tolkien, and held the
position until 1963.

 Wrenn was a Fellow of Pembroke College, Oxford.

 He was also a member of the Oxford literary discussion group known as the "Inklings", which included C. S. Lewis and Tolkien.

 Some of the work published by Wrenn includes "The English Language" (1949), "A Study of Old English Literature" (1967)"," and "An Old English Grammar," written
with Randolph Quirk (1955, rev. 1957).

 His literary interests were primarily comparative literature and later poets including T. S. Elliot.
</item 16>

<item 17>
William Pynchon
William Pynchon (October 11, 1590 – October 29, 1662) was an English colonist and fur trader in North America best known as the founder of Springfield,
Massachusetts, USA.

 He was also a colonial treasurer, original patentee of the Massachusetts Bay Colony, and the iconoclastic author of the New World's first banned book.

 An original settler of Roxbury, Massachusetts, Pynchon became dissatisfied with that town's notoriously rocky soil and in 1635, led the initial settlement
expedition to Springfield, Hampden County, Massachusetts, where he found exceptionally fertile soil and a fine spot for conducting trade.

 In 1636, he returned to officially purchase its land, then known as "Agawam."

 In 1640, Springfield was officially renamed after Pynchon's home village, now a suburb of Chelmsford in Essex, England — due to Pynchon's grace following a
dispute with Hartford, Connecticut's Captain John Mason over, essentially, whether to treat local natives as friends or enemies.

 (Pynchon was a man of peace and also very business-minded — thus he advocated for friendship with the region's natives.)
</item 17>

<item 18>
The entries profile writers, artists, scholars, and public figures across literature, journalism, film, and politics. Highlights include Thomas Merton, the
Catholic monk and writer honored by a peace award and studied by an international society; W. Somerset Maugham, whose namesake prize supports young writers’
travel; and notable authors such as Mencken, Orwell, Updike, Malamud, Chatwin, and Gass. Other topics include literary awards, bibliographies, influential
editors, Camb
</item 18>

<item 19>
Thomas Merton
Thomas Merton, O.C.S.O. (January 31, 1915 – December 10, 1968) was an American Catholic writer, theologian and mystic.

 A Trappist monk of the Abbey of Gethsemani, Kentucky, he was a poet, social activist, and student of comparative religion.

 In 1949, he was ordained to the priesthood and given the name Father Louis.
</item 19>

<item 20>
Godwin Birchenough
The Very Reverend Godwin Birchenough (27 October 1880, Macclesfield, Cheshire – 3 March, 1953) was the only son of Walter Edwin Birchenough and was the grandson
of John Birchenough, a prominent Macclesfield silk manufacturer.

 Godwin Birchenough, who was also a nephew of Sir Henry Birchenough, the President of the British South Africa Company, was educated at Rugby and Oriel College,
Oxford.

 Birchenough was ordained in 1905 and was Vicar of Moor Allerton between 1913 and 1921.

 He became an honorary Canon of Chelmsford Cathedral in 1933 and in 1941 became Dean of Ripon Cathedral, becoming Dean Emeritus in 1951.

 An eminent author, he was also vice chairman of the Additional Curates Society between 1934 and 1944.

 Godwin Birchenough married Edith, daughter of Ernest Keay in 1912, he died on 3 March 1953.
</item 20>
=== END ITEM id=0b51dfee3b298852 ===
